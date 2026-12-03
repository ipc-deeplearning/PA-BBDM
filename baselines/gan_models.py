"""Adapters for the three official manuscript GAN implementations, MM16 -> HE."""
import importlib
import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT/'vendor'


def options(name,train=True):
    return Namespace(input_nc=16,output_nc=3,ngf=64,ndf=64,nef=64,isTrain=train,
        device=torch.device('cuda'),gpu_ids=[0],checkpoints_dir=str(ROOT/'checkpoints'),name=name,
        preprocess='none',direction='AtoB',lr=1e-4,beta1=.5,init_gain=.02,
        norm='batch' if name=='pix2pix' else 'instance',netG='unet_256',netD='basic' if name=='pix2pix' else 'basic_256_multi',
        n_layers_D=3,no_dropout=False,init_type='normal' if name=='pix2pix' else 'xavier',
        gan_mode='vanilla' if name=='pix2pix' else 'lsgan',lambda_L1=100. if name=='pix2pix' else 10.,
        batch_size=4,nz=8,nl='relu',use_dropout=False,where_add='all',upsample='basic',
        netE='resnet_256',netD2='basic_256_multi',num_Ds=2,conditional_D=False,no_encode=True,
        lambda_GAN=1.,lambda_GAN2=1.,lambda_z=.5,lambda_kl=.01,use_same_D=False)


def require_grads(net,value):
    for p in net.parameters():p.requires_grad_(value)


class OfficialGAN:
    def __init__(self,name,train=True):
        self.name=name;self.opt=options(name,train)
        folder='pytorch-CycleGAN-and-pix2pix-master' if name=='pix2pix' else 'BicycleGAN-master'
        # One model per subprocess: both official repositories use the name models.
        sys.path.insert(0,str(VENDOR/folder))
        expected=VENDOR/folder/'models'
        if 'models' in sys.modules:
            assert Path(sys.modules['models'].__file__).resolve().parent==expected.resolve(),'Use separate processes for official GAN repositories'
        module=importlib.import_module('models.pix2pix_model' if name=='pix2pix' else 'models.bicycle_gan_model')
        cls=module.Pix2PixModel if name=='pix2pix' else module.BiCycleGANModel
        self.model=cls(self.opt)
        if name=='pix2pix':
            # Current upstream moved initialization/device placement from define_G/D
            # to BaseModel.setup. Apply that phase without its filesystem scheduler.
            for key in self.model.model_names:
                net=getattr(self.model,'net'+key)
                setattr(self.model,'net'+key,module.networks.init_net(net,self.opt.init_type,self.opt.init_gain).cuda())
            if train:
                self.model.optimizer_G=torch.optim.Adam(self.model.netG.parameters(),lr=1e-4,betas=(.5,.999))
                self.model.optimizer_D=torch.optim.Adam(self.model.netD.parameters(),lr=1e-4,betas=(.5,.999))
                self.model.optimizers=[self.model.optimizer_G,self.model.optimizer_D]
        self.G=self.model.netG
        self.optimizers=self.model.optimizers if train else []
        self.networks={n:getattr(self.model,'net'+n) for n in self.model.model_names}

    def optimize(self,batch):
        self.model.set_input(batch);self.model.optimize_parameters()

    def losses(self):
        return {n:float(getattr(self.model,'loss_'+n).detach()) if torch.is_tensor(getattr(self.model,'loss_'+n)) else float(getattr(self.model,'loss_'+n)) for n in self.model.loss_names}

    def predict(self,A):
        if self.name=='bicyclegan':return self.G(A,torch.randn(len(A),8,device=A.device))
        return self.G(A)

    def train(self):
        for net in self.networks.values():net.train()


def file_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


class RegGAN:
    def __init__(self,train=True):
        folder=VENDOR/'Reg-GAN-main'
        generators=file_module('official_reg_generators',folder/'Model/CycleGan.py')
        pkg=types.ModuleType('official_reg_trainer');pkg.__path__=[str(folder/'trainer')]
        sys.modules[pkg.__name__]=pkg
        reg=importlib.import_module('official_reg_trainer.reg')
        transformer=importlib.import_module('official_reg_trainer.transformer')
        self.G=generators.Generator(16,3).cuda()
        self.networks={'G':self.G};self.optimizers=[]
        if train:
            self.D=generators.Discriminator(3).cuda()
            self.R=reg.Reg(256,256,3,3).cuda()
            self.warp=transformer.Transformer_2D().cuda()
            self.networks.update(D=self.D,R=self.R)
            self.optimizerG=torch.optim.Adam(self.G.parameters(),lr=1e-4,betas=(.5,.999))
            self.optimizerR=torch.optim.Adam(self.R.parameters(),lr=1e-4,betas=(.5,.999))
            self.optimizerD=torch.optim.Adam(self.D.parameters(),lr=1e-4,betas=(.5,.999))
            self.optimizers=[self.optimizerG,self.optimizerR,self.optimizerD]
        self.values={}

    def optimize(self,batch):
        A=batch['A'].cuda(non_blocking=True);B=batch['B'].cuda(non_blocking=True)
        require_grads(self.D,False)
        self.optimizerG.zero_grad(set_to_none=True);self.optimizerR.zero_grad(set_to_none=True)
        fake=self.G(A);flow=self.R(fake,B)
        # Spatial sampling uses float32, retaining the official dy/dx grid convention.
        warped=self.warp(fake.float(),flow.float())
        correction=20*(warped-B).abs().mean()
        dy=flow[:,:,1:,:]-flow[:,:,:-1,:];dx=flow[:,:,:,1:]-flow[:,:,:,:-1]
        smooth=10*(dy.float().square().mean()+dx.float().square().mean())
        adv=(self.D(fake)-1).float().square().mean()
        total=correction+smooth+adv;total.backward()
        self.optimizerR.step();self.optimizerG.step()
        require_grads(self.D,True);self.optimizerD.zero_grad(set_to_none=True)
        with torch.no_grad():fake2=self.G(A)
        dloss=self.D(fake2).float().square().mean()+(self.D(B)-1).float().square().mean()
        dloss.backward();self.optimizerD.step()
        self.values={'G':total.detach(),'D':dloss.detach(),'correction':correction.detach(),'smooth':smooth.detach(),'adversarial':adv.detach()}

    def losses(self):return {k:float(v) for k,v in self.values.items()}
    def predict(self,A):return self.G(A)  # Never use target/R at validation or test.
    def train(self):
        for net in self.networks.values():net.train()


def create_model(name,train=True):
    return RegGAN(train) if name=='reggan' else OfficialGAN(name,train)


class GeneratorEMA:
    def __init__(self,net,decay=.995):
        self.decay=decay;self.shadow={k:v.detach().clone() for k,v in net.state_dict().items()}
    @torch.no_grad()
    def update(self,net):
        for k,v in net.state_dict().items():
            if v.is_floating_point():self.shadow[k].lerp_(v.detach(),1-self.decay)
            else:self.shadow[k].copy_(v)
