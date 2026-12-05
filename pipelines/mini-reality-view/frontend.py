"""Apply the pinned DrivingForward SingleFrame network to the calibrated AV2 ring."""
import argparse
import bisect
import json
import sys
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT = Path('/work')
CAMERAS = ['ring_' + name for name in ('front_center', 'front_left', 'front_right', 'side_left',
                                       'side_right', 'rear_left', 'rear_right')]
WH = (832, 480)
SOURCE = (640, 352)
repo = ROOT / 'frontend_src'
sys.path.insert(0, '/mini/scripts_port')
import port_env
port_env.prepare(repo)
from ffgs_chase import SingleFrame, chase_geometry
from live_egoctl import ego_control
from models import DrivingForwardModel
from rv.compose.ego_car_pbr import EgoCar, SHADOW
from rv.splat.raster_torch import render as render_car


def overlap(self, feats, masks, count):
    a = feats[0] + feats[3] + feats[4]
    b = feats[1] + feats[2] + feats[5]
    # AV2 replaces the central rear camera with two. Where they see the same
    # voxel expose one view to each of the two learned overlap channels.
    rear_pair = masks[5] & masks[6]
    pair = rear_pair.to(feats[6].dtype)
    voxel = torch.cat((a + feats[6] * pair, b + feats[6] * (1 - pair)), dim=1)
    return self.conv_overlap(voxel) * (count == 2).float()


def self_masks():
    # Static hood outlines from this rig's RGB at network resolution.
    # Points specified on the 320x160 preview canvas, then scaled with the RGB.
    boundaries = {
        'ring_front_center': [(0,149),(50,144),(113,141),(161,141),(216,141),(272,145),(319,149)],
        'ring_rear_left': [(0,138),(43,136),(95,135),(128,138),(168,140),(192,144),(214,151),(239,159)],
        'ring_rear_right': [(87,159),(107,152),(129,145),(157,140),(190,136),(227,134),(265,135),(319,138)],
    }
    masks = []
    for name in CAMERAS:
        im = Image.new('L', SOURCE, 255)
        if name in boundaries:
            points = boundaries[name]
            points = points + [(points[-1][0],160),(points[0][0],160)]
            ImageDraw.Draw(im).polygon([(round(x*640/320), round(y*352/160)) for x,y in points], fill=0)
        masks.append(np.asarray(im))
    return torch.from_numpy(np.stack(masks))[None,:,None].cuda().float() / 255


def calibration(sf, calibration_dir=Path('/av2/calibration')):
    intr = pd.read_feather(calibration_dir/'intrinsics.feather').set_index('sensor_name')
    extr = pd.read_feather(calibration_dir/'egovehicle_SE3_sensor.feather').set_index('sensor_name')
    ks, es, sizes = [], [], []
    for name in CAMERAS:
        r, e = intr.loc[name], extr.loc[name]
        size = (int(r.width_px), int(r.height_px))
        sizes.append(size)
        k = np.eye(4)
        k[0,0], k[1,1], k[0,2], k[1,2] = r.fx_px, r.fy_px, r.cx_px, r.cy_px
        k[0] *= SOURCE[0] / size[0]
        k[1] *= SOURCE[1] / size[1]
        ks.append(k)
        t = np.eye(4)
        t[:3,:3] = Rotation.from_quat([e.qx, e.qy, e.qz, e.qw]).as_matrix()
        t[:3,3] = [e.tx_m, e.ty_m, e.tz_m]
        es.append(t)
    extrinsics = torch.tensor(np.stack(es),dtype=torch.float32,device='cuda')[None]
    batch = dict(extrinsics=extrinsics, extrinsics_inv=torch.linalg.inv(extrinsics), mask=self_masks())
    for scale in range(sf.model.fusion_level + 2):
        k = np.stack(ks)
        k[:,:2] /= 2**scale
        batch['K',scale] = torch.from_numpy(k).float()[None].cuda()
        batch['inv_K',scale] = torch.from_numpy(np.linalg.inv(k)).float()[None].cuda()
    return batch, sizes


def sprite():
    k, e, eye = chase_geometry('tpv', WH)
    def gpu(a):
        return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    car = EgoCar('cuda', paint=(.46,.47,.49), sky_tint=.25, light=1.2)
    xyz, rgb, rad = car.shade(torch.eye(3,device='cuda'),gpu([0,0,0]),gpu(eye),None,None)
    body = car.mat != SHADOW
    def project(sel):
        return render_car(xyz[sel],rgb[sel],rad[sel],gpu(k),gpu(e),*WH,fill_holes=1)
    car_img, shadow_img = project(body), project(~body)
    shadow = shadow_img.alpha * (1-shadow_img.rgb.mean(-1)) * .55
    return dict(rgb=car_img.rgb.cpu().numpy(),alpha=car_img.alpha.cpu().numpy(),shadow=shadow.cpu().numpy())


@torch.inference_mode()
def load_frontend(wh=WH):
    torch.manual_seed(0)
    torch.set_num_threads(3)
    load = torch.load
    def tensor_load(*args, **kwargs):
        return load(*args, **(kwargs | {'weights_only': True}))
    with patch.object(torch, 'load', tensor_load):
        sf = SingleFrame(repo, ROOT/'models/df', 'tpv', clean=True, wh=wh)
    model = sf.model
    fusion = model.depth_net.fusion_net
    feats = [torch.rand(1,fusion.v_dim_o[0]//2,30,device='cuda') for _ in range(6)]
    masks = [torch.rand(1,1,30,device='cuda')>.5 for _ in feats]
    feats = [x*m for x,m in zip(feats,masks)]
    count = torch.stack(masks).sum(0)
    original = fusion.preprocess_overlap(feats,masks,count)
    modified = overlap(fusion, feats+[torch.zeros_like(feats[0])],masks+[torch.zeros_like(masks[0])],count)
    torch.testing.assert_close(original, modified, rtol=0, atol=0)
    for node in [model,model.depth_net,fusion]:
        node.num_cams = len(CAMERAS)
    fusion.preprocess_overlap = MethodType(overlap, fusion)
    stock_gaussian = model.get_gaussian_data
    def masked_cloud(inputs, outputs, cam):
        stock_gaussian(inputs,outputs,cam)
        outputs['cam',cam]['pts_valid',0,0] &= inputs['mask'][:,cam].flatten(1) > .5
    model.get_gaussian_data = masked_cloud
    return sf


@torch.inference_mode()
def main(log=None, output=ROOT, start=48, frame_count=65):
    sf = load_frontend()
    camera_dir = log/'sensors/cameras' if log else Path('/av2/cameras')
    batch, sizes = calibration(sf, (log or Path('/av2'))/'calibration')
    output.mkdir(parents=True, exist_ok=True)
    ego = sprite()
    np.savez(output/'sprite.npz', **ego)
    indexes = [sorted(int(p.stem) for p in (camera_dir/n).glob('*.jpg')) for n in CAMERAS]
    if frame_count < 1 or start < 0 or start + 2 * (frame_count - 1) >= len(indexes[0]):
        raise ValueError('Requested frame range is outside the front camera log.')
    indices = range(start, start + 2 * frame_count, 2)
    rows, frames, masks, raw = [], [], [], []
    for idx in indices:
        tick = indexes[0][idx]
        exposures, images = [], []
        for name, times, size in zip(CAMERAS, indexes, sizes):
            tt = times[bisect.bisect_right(times,tick)-1]
            assert 0 <= tick-tt <= 55_000_000
            exposures.append(tt)
            with Image.open(camera_dir/name/f'{tt}.jpg') as im:
                assert im.size == size
                images.append(np.asarray(im.convert('RGB').resize(SOURCE,Image.Resampling.LANCZOS)))
        rgb = torch.from_numpy(np.stack(images)).cuda()[None].permute(0,1,4,2,3).contiguous().float()/255
        batch['color',0,0] = batch['color_aug',0,0] = rgb
        img, duration, alpha = sf.chase_frame(batch,coverage=True,crop_top=0)
        img = img.permute(1,2,0).numpy()
        coverage = (alpha.numpy() >= .10)
        with_ego, keep = ego_control(img[None],coverage[None],ego)
        frames.append(with_ego[0])
        masks.append(keep[0])
        raw.append(img)
        rows.append(dict(index=idx, ts_ns=tick, exposures=exposures, coverage=float(coverage.mean()),
                         inference_render_s=duration[1]))
        if len(rows) == 1 or len(rows) % 8 == 0:
            print('tick',idx,'coverage',round(coverage.mean(),3),'render_s',round(duration[1],2),flush=True)
    np.savez(output/'control.npz', raw=np.stack(raw), rgb=np.stack(frames), coverage=np.stack(masks))
    (output/'ticks-mini.json').write_text(json.dumps(dict(cameras=CAMERAS,frames=rows),indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, help='AV2 log with sensors/cameras and calibration')
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--start', type=int, default=48, help='First front camera frame of the clip')
    parser.add_argument('--frames', type=int, default=65, help='Number of output frames at stride 2')
    args = parser.parse_args()
    main(args.log, args.output, args.start, args.frames)
