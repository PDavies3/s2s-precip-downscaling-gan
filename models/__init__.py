from models.variant1_srgan import SRGANGenerator
from models.variant2_pix2pix import Pix2PixGenerator
from models.variant3_unet import HybridGenerator
from models.variant4_stfagan import STFAGenerator
from models.discriminator import Pix2PixDiscriminator

def get_models(variant_id, num_dynamic_channels, num_static_channels, device):
    # Channel counts come from the caller (a probe batch off the configured
    # dataloader) rather than a shared config module -- adding a predictor
    # variable to a YAML config changes these automatically, no code here
    # needs to change.

    # Every discriminator is CONDITIONAL: it sees the (aligned, upsampled)
    # coarse inputs + static context alongside the rain field, so it can judge
    # whether rain is in the right PLACE for these inputs, not just whether it
    # looks like rain (variants 1/3 used to get only the rain field).
    total_inputs = num_dynamic_channels + num_static_channels
    netD = Pix2PixDiscriminator(in_channels=total_inputs + 1)

    if variant_id == 1:
        netG = SRGANGenerator(in_channels=num_dynamic_channels, static_in_channels=num_static_channels)

    elif variant_id == 2:
        netG = Pix2PixGenerator(in_channels=total_inputs)

    elif variant_id == 3:
        netG = HybridGenerator(in_channels=num_dynamic_channels, static_in_channels=num_static_channels)

    elif variant_id == 4:
        netG = STFAGenerator(dynamic_in_channels=num_dynamic_channels, static_in_channels=num_static_channels)

    else:
        raise ValueError(f"Requested configuration target Variant '{variant_id}' is invalid.")

    return netG.to(device), netD.to(device)
