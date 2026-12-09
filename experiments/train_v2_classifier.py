"""Explicit opt-in checkpoint training; local datasets only. Never overwrite."""
import argparse,json,random
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from src.v2.adapters import build,sha256
from src.v2.datasets import CIFAR_SPECS

def encode_features(model, loader, device):
    features, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            features.append(model(images.to(device)).cpu())
            labels.append(targets)
    return TensorDataset(torch.cat(features), torch.cat(labels))


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['resnet18','mobilenet_v3_small','densenet121'],required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cpu');
    p.add_argument('--dataset', choices=CIFAR_SPECS, default='cifar10')
    p.add_argument('--train-parquet', type=Path, help='Official CIFAR training parquet with img and label/fine_label columns')
    p.add_argument('--train-samples', type=int, help='Limit the shuffled training partition for a pilot')
    p.add_argument('--validation-samples', type=int, help='Limit the separate validation partition for a pilot')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--imagenet-init', action='store_true', help='Initialize ResNet or MobileNet with verified torchvision ImageNet weights before supervised CIFAR fine-tuning')
    p.add_argument('--linear-probe', action='store_true', help='Freeze the ImageNet ResNet backbone and fit the CIFAR head')
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<2 or args.threads<1:
        p.error('Invalid training settings')
    if args.train_samples is not None and args.train_samples < args.batch_size:
        p.error('Training subset must contain a full batch')
    if args.validation_samples is not None and args.validation_samples < 1:
        p.error('Validation subset must contain at least one input')
    if args.imagenet_init and args.model not in ('resnet18', 'mobilenet_v3_small'):
        p.error('--imagenet-init requires resnet18 or mobilenet_v3_small')
    if args.linear_probe and (args.model != 'resnet18' or not args.imagenet_init):
        p.error('--linear-probe requires resnet18 with --imagenet-init')
    torch.set_num_threads(args.threads)
    from torchvision.datasets import CIFAR10, CIFAR100
    from torchvision.transforms import ToTensor, Normalize, Compose, RandomHorizontalFlip, RandomCrop
    torch.manual_seed(args.seed);random.seed(args.seed);torch.use_deterministic_algorithms(True)
    classes, preprocessing, mean, std, label_column = CIFAR_SPECS[args.dataset]
    norm = Normalize(mean, std)
    train_transform = Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), ToTensor(), norm])
    validation_transform = Compose([ToTensor(), norm])
    if args.train_parquet:
        import pandas as pd
        from src.v2.datasets import CifarParquet
        table = pd.read_parquet(args.train_parquet, columns=['img', label_column])
        if len(table) != 50_000 or not table[label_column].between(0, classes - 1).all():
            raise ValueError('Expected official CIFAR training partition (50,000 rows)')
        train = CifarParquet(table, train_transform, label_column)
        val = CifarParquet(table, validation_transform, label_column)
    else:
        dataset_class = CIFAR10 if args.dataset == 'cifar10' else CIFAR100
        train = dataset_class(args.data_dir, train=True, download=False, transform=train_transform)
        val = dataset_class(args.data_dir, train=True, download=False, transform=validation_transform)
    ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed)).tolist();n=int(.9*len(ids))
    train_ids = ids[:n][:args.train_samples]
    validation_ids = ids[n:][:args.validation_samples]
    tr=DataLoader(Subset(train,train_ids),batch_size=args.batch_size,shuffle=True,drop_last=True,generator=torch.Generator().manual_seed(args.seed));va=DataLoader(Subset(val,validation_ids),batch_size=args.batch_size)
    model = build(args.model, classes=classes, synthetic=True, device=args.device).model
    initialization = 'random'
    if args.imagenet_init:
        from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights

        resnet = args.model == 'resnet18'
        weights = ResNet18_Weights.IMAGENET1K_V1 if resnet else MobileNet_V3_Small_Weights.IMAGENET1K_V1
        state = weights.get_state_dict(progress=False, check_hash=True, map_location='cpu')
        head = model.state_dict()
        prefix = 'fc' if resnet else 'classifier.3'
        for suffix in ('weight', 'bias'):
            state[f'{prefix}.{suffix}'] = head[f'{prefix}.{suffix}']
        if resnet:
            # The CIFAR stem uses the central 3×3 of the pretrained 7×7 kernel.
            state['conv1.weight'] = state['conv1.weight'][:, :, 2:5, 2:5].contiguous()
        model.load_state_dict(state, strict=True)
        initialization = f'torchvision:{weights}'
        if resnet:
            initialization += ':center_crop_7x7_stem_to_3x3'
    m = model
    if args.linear_probe:
        m = model.fc
        model.fc = torch.nn.Identity()
        train_features = encode_features(model, tr, args.device)
        validation_features = encode_features(model, va, args.device)
        model.fc = m
        tr = DataLoader(train_features, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
        va = DataLoader(validation_features, batch_size=args.batch_size)
        initialization += ':frozen_backbone'
    opt=torch.optim.AdamW(m.parameters(),lr=.001);lossfn=torch.nn.CrossEntropyLoss();best=-1;history=[]
    args.output.mkdir(parents=True,exist_ok=False);checkpoint=args.output/'checkpoint.pt'
    for epoch in range(args.epochs):
        m.train()
        for x,y in tr:
            x,y=x.to(args.device),y.to(args.device);opt.zero_grad();loss=lossfn(m(x),y);loss.backward();opt.step()
        m.eval();correct=total=0
        with torch.inference_mode():
            for x,y in va:
                correct+=int((m(x.to(args.device)).argmax(-1)==y.to(args.device)).sum());total+=len(y)
        acc=correct/total;history.append({'epoch':epoch+1,'validation_accuracy':acc});print(history[-1])
        if acc>best: best=acc;torch.save(model.state_dict(),checkpoint)
    manifest={args.model:{'path':str(checkpoint.resolve()),'sha256':sha256(checkpoint),'preprocessing':preprocessing,'validation_accuracy':best,'initialization':initialization,'seed':args.seed,'epochs':args.epochs,'train_split':f'{args.dataset}:train','train_parquet_sha256':sha256(args.train_parquet) if args.train_parquet else None,'train_samples':len(train_ids),'validation_samples':len(validation_ids),'batch_size':args.batch_size,'torch':torch.__version__,'linear_probe':args.linear_probe,'history':history}}
    (args.output/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2));(args.output/'split_ids.json').write_text(json.dumps({'train':train_ids,'validation':validation_ids}))
if __name__=='__main__': main()
