import zarr
import numpy as np

root  = zarr.open('/home/robotics/rlintern/OSC_control/diffusion_policy/data/demos/replay_buffer.zarr', mode='r')

print("Keys at root:")
print(list(root.keys()))

print(root['data'], root['meta'])
print("Observation keys:")
print(list(root["obs"].keys()))

tcp = root["observations"]["tcp_force"]

print("shape:", tcp.shape)
print("dtype:", tcp.dtype)

tcp = root["observations"]["tcp_force"]

print(tcp[:10])


tcp = root["observations"]["tcp_force"][:]

force_norm = np.linalg.norm(tcp[:, :3], axis=1)

print("min:", force_norm.min())
print("max:", force_norm.max())
print("mean:", force_norm.mean())