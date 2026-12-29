import world
import dataloader
import model

dataset = dataloader.Loader(path="../data/" + world.dataset)

print('===========config================')
from pprint import pprint
pprint(world.config)
print("cores for test:", world.CORES)
print("Test Topks:", world.topks)
print('===========end===================')

MODELS = {
    'mf': model.PureMF,
    'lgn': model.LightGCN,
    'adapool': model.AdaPoolLightGCN,
}
