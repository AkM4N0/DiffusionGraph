from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

dataset = PyGLinkPropPredDataset(name="tgbl-wiki", root="./data")
data = dataset.get_TemporalData()   # PyG TemporalData
print(data)  # src, dst, t, msg 