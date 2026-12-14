class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def get_r50_b16_config():
    c = AttrDict()
    c.hidden_size = 768
    c.transformer = AttrDict(mlp_dim=3072, num_heads=12, num_layers=12, attention_dropout_rate=0.0, dropout_rate=0.1)
    c.resnet = AttrDict(num_layers=(3, 4, 9), width_factor=1)
    c.decoder_channels = (256, 128, 64, 16)
    c.skip_channels = [512, 256, 64, 0]
    return c
