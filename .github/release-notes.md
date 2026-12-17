## Install the demo

Put `mlp3ds.3dsx` in `sdmc:/3ds/` and open it from the Homebrew Launcher. `mlp3ds-gesture.3dsx` is the gesture example: teach it three motions with the gyroscope, then it tells them apart. `mlp3ds-paddle.3dsx` is a paddle game whose CPU learns where your shots land.

## Use the library

`mlp3ds-3ds.tar.gz` holds the library built for the 3DS. Unpack it into devkitPro's portlibs:

```sh
tar -xzf mlp3ds-3ds.tar.gz -C $DEVKITPRO/portlibs/3ds
```

Then link `-lmlp3ds`, or `-lmlp3ds-infer` for a program that only runs networks. [Run it on your 3DS](https://0xpayne.github.io/mlp3ds/get-started/run-on-3ds/) has the Makefile lines.

## Credits

`mlp3ds.3dsx` bundles the MNIST dataset by Yann LeCun, Corinna Cortes and Christopher Burges, distributed under the Creative Commons Attribution-Share Alike 3.0 license. The shipped weights were trained on it. The code is MIT.
