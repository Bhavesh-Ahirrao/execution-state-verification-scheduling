"""Explicit supported model contracts; pretrained checkpoints fail closed."""
from dataclasses import dataclass
import hashlib
import torch
from torch import nn


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

class SequenceClassifier(nn.Module):
    def __init__(self, classes=10, text=False, gru=False):
        super().__init__(); self.text=text
        self.embedding=nn.Embedding(128,16) if text else nn.Identity()
        self.rnn=(nn.GRU if gru else nn.LSTM)(16,16,batch_first=True)
        self.head=nn.Linear(16,classes)
    def forward(self,x):
        x,_=self.rnn(self.embedding(x)); return self.head(x[:,-1])

class TinyTransformer(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.proj=nn.Linear(16,32)
        self.encoder=nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)
        self.head=nn.Linear(32,classes)
    def forward(self,x):
        return self.head(self.encoder(self.proj(x)).mean(1))

class TinyVisionTransformer(nn.Module):
    """Small CIFAR-size patch transformer; not a pretrained timm/DeiT model."""
    def __init__(self,classes):
        super().__init__()
        self.patch=nn.Conv2d(3,64,4,stride=4)
        self.pos=nn.Parameter(torch.zeros(1,64,64))
        self.encoder=nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True)
        self.head=nn.Linear(64,classes)
    def forward(self,x):
        z=self.patch(x).flatten(2).transpose(1,2)+self.pos
        return self.head(self.encoder(z).mean(1))

@dataclass
class Adapter:
    name: str
    model: nn.Module
    modality: str
    shape: tuple
    classes: int
    sites: tuple
    checkpoint_hash: str | None
    synthetic_only: bool
    def logits(self, output):
        if not isinstance(output,torch.Tensor) or output.ndim!=2 or output.shape[1]!=self.classes:
            raise ValueError('Expected [batch, classes] classification logits')
        return output
    def validate_input(self,x):
        if x.ndim!=len(self.shape)+1 or tuple(x.shape[1:])!=self.shape or x.shape[0]==0:
            raise ValueError(f'{self.name} requires batch x {self.shape}')
        if self.modality=='text':
            if x.dtype!=torch.long or (x<0).any() or (x>=128).any():
                raise ValueError('Expected token IDs in [0,128)')
        elif x.dtype!=torch.float32 or not torch.isfinite(x).all():
            raise ValueError('Expected finite FP32 input')


CUSTOM_REGISTRY = {}

def register(name, factory):
    """Register a trusted local factory returning (model, modality, shape, sites).

    Factories must implement batch-first FP32 activation and classifier contracts.
    Never deserialize arbitrary user-supplied model objects.
    """
    if not name or name in REGISTRY or name in CUSTOM_REGISTRY or not callable(factory):
        raise ValueError('Invalid or duplicate model registration')
    CUSTOM_REGISTRY[name]=factory


def build(name,classes=10,checkpoint=None,expected_hash=None,device='cpu',synthetic=False):
    if classes<2: raise ValueError('Classification requires at least two classes')
    if name in ('resnet18','mobilenet_v3_small','densenet121'):
        from torchvision import models
        if name=='resnet18':
            m=models.resnet18(weights=None,num_classes=classes)
            m.conv1=nn.Conv2d(3,64,3,1,1,bias=False); m.maxpool=nn.Identity()
            sites=('layer1','layer2','layer3','layer4')
        elif name=='mobilenet_v3_small':
            m=models.mobilenet_v3_small(weights=None,num_classes=classes)
            sites=('features.1','features.4','features.8','features.12')
        else:
            m=models.densenet121(weights=None,num_classes=classes)
            sites=('features.denseblock1','features.denseblock2','features.denseblock3','features.denseblock4')
        modality,shape='image',(3,32,32)
    elif name == 'deit_tiny_patch16_224':
        try:
            from timm import create_model
        except ImportError as exc:
            raise ImportError('Install requirements-vit.txt to enable trained DeiT-Tiny') from exc
        m = create_model(name + '.fb_in1k', pretrained=False, num_classes=classes)
        sites = ('patch_embed', 'blocks.2', 'blocks.5', 'blocks.8', 'blocks.11')
        modality, shape = 'image', (3, 224, 224)
    elif name=='vit_tiny':
        m=TinyVisionTransformer(classes);sites=('patch','encoder');modality,shape='image',(3,32,32)
    elif name=='mlp':
        m=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,classes))
        sites=('0','1'); modality,shape='tabular',(16,)
    elif name in ('lstm','gru','text_lstm'):
        m=SequenceClassifier(classes,text=name=='text_lstm',gru=name=='gru')
        # Only sequence output (path 0) is selected by the campaign.
        sites=('rnn',); modality,shape=('text',(12,)) if name=='text_lstm' else ('time_series',(12,16))
    elif name=='audio_cnn':
        m=nn.Sequential(nn.Conv1d(1,8,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(8,classes))
        sites=('0','1'); modality,shape='audio',(1,128)
    elif name == 'audio_spectral_cnn':
        m = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 24, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(16), nn.Flatten(), nn.Linear(384, classes),
        )
        sites = ('1', '3', '4')
        modality, shape = 'audio', (1, 128)
    elif name=='tiny_transformer':
        m=TinyTransformer(classes); sites=('proj','encoder'); modality,shape='sequence',(12,16)
    elif name in CUSTOM_REGISTRY:
        m,modality,shape,sites=CUSTOM_REGISTRY[name](classes)
    else: raise ValueError(f'Unsupported model: {name}')
    if not isinstance(m,nn.Module) or not shape or not sites or any(site not in dict(m.named_modules()) for site in sites):
        raise ValueError('Invalid registered model contract')
    digest=None
    if checkpoint is not None:
        if not expected_hash: raise ValueError('Expected SHA-256 is mandatory')
        digest=sha256(checkpoint)
        if digest.lower()!=expected_hash.lower(): raise ValueError('Checkpoint hash mismatch')
        m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    elif not synthetic:
        raise FileNotFoundError('Trained checkpoint required; random weights only in explicit synthetic mode')
    return Adapter(name,m.to(device).eval(),modality,shape,classes,sites,digest,synthetic)

REGISTRY=('resnet18','mobilenet_v3_small','densenet121','mlp','lstm','gru','text_lstm','audio_cnn','tiny_transformer','vit_tiny','audio_spectral_cnn','deit_tiny_patch16_224')
