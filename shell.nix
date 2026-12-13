{
  mkShell,
  uv,

  # for code format
  ruff,
  taplo,
  treefmt,

  python313,

  glibc,
  lib,
  zlib,
  libglvnd,
  libx11,
  libxrender,
  stdenv,
  addDriverRunpath,
}:
mkShell {
  env = {
    UV_PYTHON_PREFERENCES = "system";
    NIX_LD_LIBRARY_PATH = lib.makeLibraryPath [
      addDriverRunpath.driverLink
      glibc
      zlib
      stdenv.cc.cc
      libglvnd
      libx11
      libxrender
    ];
    NON_NIXOS_LD_PRELOAD = "/usr/lib/x86_64-linux-gnu/libcuda.so:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1";
  };
  shellHook = ''
    current_python=$(readlink -f "$(which python)")
    venv_python=".venv/bin/python"
    if [ -e "$venv_python" ]; then
      venv_python_real=$(readlink -f "$venv_python")
      if [ "$venv_python_real" != "$current_python" ]; then
        echo "Recreating .venv Python because it points to:"
        echo "  $venv_python_real"
        echo "but this Nix shell provides:"
        echo "  $current_python"
        rm "$venv_python"
      fi
    else
      echo "Creating .venv Python because $venv_python does not exist."
    fi

    uv sync

    source .venv/bin/activate
  '';
  packages = [
    python313

    uv

    # for code format
    ruff
    taplo
    treefmt
  ];
}
