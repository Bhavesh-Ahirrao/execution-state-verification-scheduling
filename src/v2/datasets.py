"""Explicit dataset contracts for local, already acquired datasets."""
from pathlib import Path
import io
import numpy as np
import torch

CIFAR_PREPROCESS='cifar10_mean_04914_04822_04465_std_02023_01994_02010'
CIFAR_MEAN=(.4914,.4822,.4465)
CIFAR_STD=(.2023,.1994,.2010)
CIFAR_SPECS = {
    'cifar10': (10, CIFAR_PREPROCESS, CIFAR_MEAN, CIFAR_STD, 'label'),
    'cifar100': (100, 'cifar100_mean_05071_04867_04408_std_02675_02565_02761',
                 (.5071, .4867, .4408), (.2675, .2565, .2761), 'fine_label'),
}

class CifarParquet:
    """Decode rows by stable positional index from a CIFAR parquet table."""

    def __init__(self, table, transform, label_column='label'):
        self.images = table['img']
        self.labels = table[label_column]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        from PIL import Image

        with Image.open(io.BytesIO(self.images.iloc[index]['bytes'])) as image:
            return self.transform(image.convert('RGB')), int(self.labels.iloc[index])


def samples(adapter,n,root,seed,synthetic,offset=0,npz=None,*,dataset='cifar10'):
    if n<1 or offset<0: raise ValueError('Invalid sample range')
    if synthetic:
        gen=torch.Generator().manual_seed(seed)
        for i in range(offset+n):
            x=torch.randint(0,128,(1,*adapter.shape),generator=gen) if adapter.modality=='text' else torch.randn((1,*adapter.shape),generator=gen)
            if i>=offset: yield i,x,i%adapter.classes
        return
    if npz:
        # Arrays must already match the trusted checkpoint preprocessing contract.
        with np.load(npz,allow_pickle=False) as f:
            x,y=f['x'],f['y']; ids=f['ids'] if 'ids' in f else np.arange(len(x))
            if len(x)!=len(y) or y.ndim!=1 or ids.ndim!=1 or len(ids)!=len(x) or len(set(map(str,ids)))!=len(ids) or offset+n>len(x): raise ValueError('Invalid NPZ sample/label/identity arrays')
            if not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>=adapter.classes).any(): raise ValueError('Invalid class labels')
            for i in range(offset,offset+n):
                z=torch.from_numpy(x[i:i+1].copy());adapter.validate_input(z);yield str(ids[i]),z,int(y[i])
        return
    classes, _, mean, std, label_column = CIFAR_SPECS[dataset]
    if adapter.modality != 'image' or adapter.classes != classes:
        raise ValueError(f'{dataset} requires an image adapter with {classes} classes')
    from torchvision import datasets
    from torchvision.transforms import ToTensor, Normalize, Compose

    transform = Compose([ToTensor(), Normalize(mean, std)])
    parquet = Path(root) / f'{dataset}_test.parquet'
    if parquet.exists():
        import pandas as pd

        table = pd.read_parquet(parquet, columns=['img', label_column])
        ds = CifarParquet(table, transform, label_column)
    else:
        dataset_class = datasets.CIFAR10 if dataset == 'cifar10' else datasets.CIFAR100
        ds = dataset_class(root=root, train=False, download=False, transform=transform)
    if offset+n>len(ds):
        raise ValueError('Requested too many distinct inputs')
    for i in range(offset,offset+n):
        x, y = ds[i]
        if not 0 <= y < classes:
            raise ValueError('Invalid CIFAR label')
        yield i, x.unsqueeze(0), y
