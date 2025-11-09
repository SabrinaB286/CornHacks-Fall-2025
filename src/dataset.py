import json, numpy as np, torch, pathlib, pandas as pd


class SequenceFolder(torch.utils.data.Dataset):

    def __init__(self, split_csv, feats_dir, labels_json, max_len=120):
        df = pd.read_csv(split_csv)
        root = pathlib.Path(feats_dir) / pathlib.Path(split_csv).stem
        self.root = root
        self.label2idx = json.load(open(labels_json))
        self.max_len = max_len

        keep = []
        for vpath, lbl in df.values:
            npz = root / (pathlib.Path(vpath).with_suffix(".npz").name)
            if npz.exists():
                keep.append((vpath, lbl))
        self.df = pd.DataFrame(keep, columns=["video_path", "label"])
        dropped = len(df) - len(self.df)
        if dropped:
            print(f"[dataset] {split_csv}: using {len(self.df)} items, dropped {dropped} missing features")

    def __len__(self): 
        return len(self.df)

    def __getitem__(self, i):
        vpath, lbl = self.df.iloc[i].values
        npz = self.root / (pathlib.Path(vpath).with_suffix(".npz").name)
        dat = np.load(npz)
        x = dat["x"]
        T, F = x.shape
        if T >= self.max_len:
            x = x[:self.max_len]; mask = np.ones(self.max_len, dtype=np.bool_)
        else:
            pad = np.zeros((self.max_len - T, F), dtype=x.dtype)
            x = np.vstack([x, pad])
            mask = np.zeros(self.max_len, dtype=np.bool_); mask[:T] = True

        y = self.label2idx.get(lbl, 0)

        # --- Augmentation (time dropout) ---
        import os
        if os.environ.get("AUG", "0") == "1":
            drop = int(0.1 * x.shape[0])
            if drop > 0:
                idx = np.random.choice(x.shape[0], drop, replace=False)
                x[idx] = 0.0

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y), torch.tensor(mask, dtype=torch.bool)


def collate(batch):
    xs, ys, ms = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), torch.stack(ms)
