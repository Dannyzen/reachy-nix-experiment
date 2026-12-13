{
  description = "Unified Reachy Cortex + Rishi + Reachy Speech/Vision + Hermes 1.0 + MuJoCo Simulator & NixOS CM4 Stack";

  inputs = {
    hermes-agent.url = "github:NousResearch/hermes-agent/fc72336501d5b7db330bf984ef57c306ae43b944";
    nixpkgs.follows = "hermes-agent/nixpkgs";
    nix2container = {
      url = "github:nlewo/nix2container/42d1df94f001a9416ef08be7b305144074aca9d2";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    llama-cpp = {
      url = "github:ggml-org/llama.cpp/4a32c88fe947583bd873da67a441138944e690a8";
      flake = false;
    };
    speech-to-speech = {
      url = "github:huggingface/speech-to-speech/562c220124a0e860188b1ea6c2644c1dfe04e612";
      flake = false;
    };
    reachy-mini = {
      url = "github:pollen-robotics/reachy_mini/538edc25ab6730c717e8febd7d0635257ce7ad96";
      flake = false;
    };
    reachy-mini-conversation-app = {
      url = "github:pollen-robotics/reachy_mini_conversation_app/2679150eefca398121e6d8685977dd139aee73b0";
      flake = false;
    };
    reachy-cortex-repo = {
      url = "github:Dannyzen/reachy-cortex";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      hermes-agent,
      nix2container,
      llama-cpp,
      speech-to-speech,
      reachy-mini,
      reachy-mini-conversation-app,
      reachy-cortex-repo,
    }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in
    {
      nixosModules = {
        reachyMini = import ./nix/nixos-module.nix;
        default = self.nixosModules.reachyMini;
      };

      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
          lib = pkgs.lib;
          pyPkgs = pkgs.python312Packages;
          websockifyPkg = pyPkgs.websockify.overridePythonAttrs {
            doCheck = false;
          };
          novncPkg = pkgs.novnc.override {
            python3 = pkgs.python312.override {
              packageOverrides = _: prev: {
                websockify = prev.websockify.overridePythonAttrs {
                  doCheck = false;
                };
              };
            };
          };

          # Upgrade patchelf 0.19.2 -> 0.19.3 (official upstream release fixing NixOS/patchelf#674
          # executable LOAD segment overlap during autoPatchelfHook) without altering stdenv bootstrap.
          patchelf_0_19_3 = pkgs.patchelf.overrideAttrs (_: {
            version = "0.19.3";
            src = pkgs.fetchurl {
              url = "https://github.com/NixOS/patchelf/releases/download/0.19.3/patchelf-0.19.3.tar.bz2";
              hash = "sha256-INviPp28StdpB4qGetACwEKXoGn/k8lftyJC3VXU3W8=";
            };
            patches = [ ];
          });

          cortexSrc = lib.cleanSourceWith {
            src = reachy-cortex-repo;
            filter =
              path: type:
              let
                rel = lib.removePrefix (toString reachy-cortex-repo + "/") (toString path);
              in
              !(
                lib.hasPrefix ".venv" rel
                || lib.hasPrefix ".jj" rel
                || lib.hasPrefix ".git" rel
                || lib.hasPrefix ".ruff_cache" rel
                || lib.hasPrefix ".pytest_cache" rel
                || lib.hasPrefix "services" rel
                || lib.hasPrefix "nix" rel
                || lib.hasPrefix "deploy" rel
                || lib.hasPrefix "result" rel
                || rel == "flake.nix"
                || rel == "flake.lock"
                || rel == ".coverage"
                || rel == "coverage.json"
              );
          };

          reachy-cortex = pyPkgs.buildPythonApplication {
            pname = "reachy-cortex";
            version = "0.2.0";
            pyproject = true;
            src = cortexSrc;
            build-system = [ pyPkgs.hatchling ];
            dependencies = [ pyPkgs.websockets ];
            nativeCheckInputs = [ pyPkgs.pytestCheckHook ];
            disabledTests = [
              "test_flake_pins_all_head_inputs_and_nix2container_outputs"
              "test_bigs_core_catalog_and_podman_compose_register_reachy_and_observability"
              "test_flake_and_service_launcher_pin_upstream_conversation_app"
            ];
            meta = {
              description = "Unified System-1/System-2 voice, vision, Re-ID, ChromaDB, AffectEngine, Bluetooth A2DP, power & Hermes cortex for Reachy Mini";
              mainProgram = "reachy-cortex-router";
            };
          };

          rishi = pyPkgs.buildPythonApplication {
            pname = "rishi";
            version = "0.1.0";
            pyproject = true;
            src = "${reachy-cortex-repo}/services/rishi";
            build-system = [ pyPkgs.hatchling ];
            nativeCheckInputs = [ pyPkgs.pytestCheckHook ];
            meta = {
              description = "Rishi client library and CLI for Reachy Mini host and Reachy Cortex interactions";
              mainProgram = "rishi";
            };
          };

          reachy-vision = pyPkgs.buildPythonApplication {
            pname = "reachy-vision";
            version = "0.1.0";
            pyproject = true;
            src = "${reachy-cortex-repo}/services/reachy-vision";
            postPatch = ''
              substituteInPlace pyproject.toml \
                --replace-fail "uv_build>=0.13.8,<0.14.0" "uv_build>=0.12.0"
            '';
            build-system = [ (pyPkgs.uv-build or pyPkgs.hatchling) ];
            dontCheckRuntimeDeps = true;
            dependencies = [
              pyPkgs.huggingface-hub
              pyPkgs.numpy
              pyPkgs.onnxruntime
              pyPkgs.opencv4
              pyPkgs.scipy
            ];
            nativeCheckInputs = [ pyPkgs.pytestCheckHook ];
            enabledTests = [
              "test_face_azimuth_formula"
            ];
            meta = {
              description = "Xeon AVX-512 0-VRAM ONNX ArcFace (512-d), RF-DETR, and ECAPA-TDNN (192-d) extractor";
              mainProgram = "reachy-vision-extractor";
            };
          };

          reachy-speech-src = pkgs.stdenvNoCC.mkDerivation {
            pname = "reachy-speech-src";
            version = "0.1.0";
            src = "${reachy-cortex-repo}/services/reachy-speech";
            installPhase = ''
              mkdir -p $out/share/reachy-speech
              cp -r pyproject.toml uv.lock src $out/share/reachy-speech/
            '';
          };

          reachy-conversation-app-src = pkgs.stdenvNoCC.mkDerivation {
            pname = "reachy-mini-conversation-app-src";
            version = "1.3.1";
            src = reachy-mini-conversation-app;
            installPhase = ''
              mkdir -p $out/share/reachy-mini-conversation-app
              cp -r . $out/share/reachy-mini-conversation-app/
            '';
          };

          speech-to-speech-src = pkgs.stdenvNoCC.mkDerivation {
            pname = "speech-to-speech-src";
            version = "head-562c2201";
            src = speech-to-speech;
            installPhase = ''
              mkdir -p $out/share/speech-to-speech
              cp -r . $out/share/speech-to-speech/
            '';
          };

          reachy-mini-src = pkgs.stdenvNoCC.mkDerivation {
            pname = "reachy-mini-src";
            version = "head-538edc25";
            src = reachy-mini;
            installPhase = ''
              mkdir -p $out/share/reachy-mini
              cp -r . $out/share/reachy-mini/
            '';
          };

          bigs-core-pkg = pkgs.stdenvNoCC.mkDerivation {
            pname = "bigs-core";
            version = "1.1.0";
            src = "${reachy-cortex-repo}/services/bigs-core";
            installPhase = ''
              mkdir -p $out/share/bigs-core/bin $out/bin
              cp -r README.md catalog.yaml $out/share/bigs-core/
              install -m 0755 bin/bigsctl $out/share/bigs-core/bin/bigsctl
              install -m 0755 bin/bigs-core-healthcheck $out/share/bigs-core/bin/bigs-core-healthcheck
              ln -s $out/share/bigs-core/bin/bigsctl $out/bin/bigsctl
              ln -s $out/share/bigs-core/bin/bigs-core-healthcheck $out/bin/bigs-core-healthcheck
            '';
          };

          reachy-motion-src = pkgs.stdenvNoCC.mkDerivation {
            pname = "reachy-motion-src";
            version = "0.1.0";
            src = "${reachy-cortex-repo}/services/reachy-motion";
            installPhase = ''
              mkdir -p $out/share/reachy-motion
              cp -r pyproject.toml uv.lock src $out/share/reachy-motion/
            '';
          };
          hermesPkg = hermes-agent.packages.${system}.minimal.override {
            version = "1.0.3";
            distance = 198;
          };

          linuxPackages = lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux (
            let
              reachy-os-power-profile = pkgs.writeShellApplication {
                name = "reachy-os-power-profile";
                runtimeInputs = [
                  pkgs.coreutils
                  pkgs.iproute2
                  pkgs.iw
                ];
                text = builtins.readFile "${reachy-cortex-repo}/scripts/reachy-os-power-profile";
              };

              reachy-speech = pkgs.writeShellApplication {
                name = "reachy-speech-launcher";
                runtimeInputs = [
                  pkgs.uv
                  pkgs.python312
                  pkgs.espeak-ng
                  pkgs.libsndfile
                  pkgs.ffmpeg
                ];
                text = ''
                  export LD_LIBRARY_PATH="${
                    lib.makeLibraryPath [
                      pkgs.stdenv.cc.cc.lib
                      pkgs.espeak-ng
                      pkgs.libsndfile
                      pkgs.zlib
                    ]
                  }:''${LD_LIBRARY_PATH:-}"
                  exec uv --directory "${reachy-speech-src}/share/reachy-speech" run "$@"
                '';
              };

              reachy-motion = pkgs.writeShellApplication {
                name = "reachy-motion-launcher";
                runtimeInputs = [
                  pkgs.uv
                  pkgs.python312
                ];
                text = ''
                  export LD_LIBRARY_PATH="${
                    lib.makeLibraryPath [
                      pkgs.stdenv.cc.cc.lib
                      pkgs.zlib
                    ]
                  }:''${LD_LIBRARY_PATH:-}"
                  exec uv --directory "${reachy-motion-src}/share/reachy-motion" run "$@"
                '';
              };

              simNativeLibs = with pkgs; [
                stdenv.cc.cc.lib
                glibc
                zlib
                libjpeg
                freetype
                lcms2
                libwebp
                openjpeg
                libtiff
                glib
                cairo
                gobject-introspection
                libGL
                libglvnd
                mesa
                glfw
                glew
                gst_all_1.gstreamer
                gst_all_1.gst-plugins-base
                gst_all_1.gst-plugins-good
                portaudio
                alsa-lib
                systemdLibs
                libusb1
                libxkbcommon
                wayland
                libx11
                libxext
                libxrender
                libxinerama
                libxcursor
                libxrandr
                libxi
                libxxf86vm
              ];

              simBasePython = pkgs.python312.withPackages (ps: [
                ps.pygobject3
                ps.pycairo
                ps.pip
                ps.websockets
              ]);

              # Immutable /nix/store MuJoCo + Reachy Mini + ChromaDB + Unified Reachy Cortex + Rishi venv,
              # ELF-patched directly against Nix store libraries via autoPatchelfHook.
              reachy-sim-venv = pkgs.stdenv.mkDerivation {
                pname = "reachy-sim-venv";
                version = "0.2.0";
                __noChroot = true;

                dontUnpack = true;
                dontConfigure = true;
                nativeBuildInputs = [
                  patchelf_0_19_3
                  pkgs.autoPatchelfHook
                  pkgs.uv
                  pkgs.git
                  pkgs.pkg-config
                  pkgs.meson
                  pkgs.ninja
                ];
                buildInputs = simNativeLibs;
                autoPatchelfIgnoreMissingDeps = true;

                buildPhase = ''
                  runHook preBuild
                  export HOME="$TMPDIR/home"
                  export UV_CACHE_DIR="$TMPDIR/uv-cache"
                  export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                  export NINJA="${pkgs.ninja}/bin/ninja"
                  mkdir -p "$HOME" "$UV_CACHE_DIR"

                  ${simBasePython}/bin/python3 -m venv --system-site-packages "$out"
                  cat > "$TMPDIR/overrides.txt" <<EOF
                  pygobject==${pyPkgs.pygobject3.version}
                  pycairo==${pyPkgs.pycairo.version}
                  EOF
                  uv pip install --no-cache --python "$out/bin/python" \
                    --override "$TMPDIR/overrides.txt" \
                    "reachy-mini[mujoco]==1.16.0" \
                    "chromadb" \
                    "pillow>=10.0" \
                    "onnxruntime" \
                    "tokenizers" \
                    "huggingface-hub" \
                    "${cortexSrc}" \
                    "${reachy-cortex-repo}/services/rishi"
                  runHook postBuild
                '';

                installPhase = ''
                  runHook preInstall
                  find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} + || true
                  runHook postInstall
                '';
              };

              giTypelibPath = lib.makeSearchPath "lib/girepository-1.0" [
                pkgs.glib.out
                pkgs.gobject-introspection
                pkgs.gst_all_1.gstreamer.out
                pkgs.gst_all_1.gst-plugins-base.out
              ];

              gstPluginPath = lib.makeSearchPath "lib/gstreamer-1.0" [
                pkgs.gst_all_1.gstreamer.out
                pkgs.gst_all_1.gst-plugins-base.out
                pkgs.gst_all_1.gst-plugins-good.out
              ];

              reachy-sim-entrypoint = pkgs.writeShellApplication {
                name = "reachy-sim-entrypoint";
                runtimeInputs = [
                  reachy-sim-venv
                  hermesPkg
                  reachy-os-power-profile
                  pkgs.xorg-server
                  pkgs.x11vnc
                  novncPkg
                  websockifyPkg
                  pkgs.curl
                  pkgs.iproute2
                  pkgs.procps
                  pkgs.alsa-utils
                  pkgs.pipewire
                  pkgs.wireplumber
                  pkgs.bluez
                  pkgs.git
                  pkgs.openssh
                  pkgs.which
                  pkgs.findutils
                  pkgs.gnugrep
                  pkgs.gnused
                  pkgs.coreutils
                  pkgs.bashInteractive
                ];
                text = ''
                  export MESA_OPENGL_DRIVER_DIR="${pkgs.mesa}"
                  export LIBGL_DRIVERS_PATH="${pkgs.mesa}/lib/dri"
                  export __GLX_VENDOR_LIBRARY_NAME="mesa"
                  export GI_TYPELIB_PATH="${giTypelibPath}:''${GI_TYPELIB_PATH:-}"
                  export GST_PLUGIN_SYSTEM_PATH_1_0="${gstPluginPath}:''${GST_PLUGIN_SYSTEM_PATH_1_0:-}"
                  export LD_LIBRARY_PATH="${lib.makeLibraryPath simNativeLibs}:''${LD_LIBRARY_PATH:-}"
                  export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                  export NOVNC_WEB_DIR="${novncPkg}/share/webapps/novnc"
                  ${builtins.readFile ./nix/sim-entrypoint.sh}
                '';
              };

              reachy-cortex-sim-oci = pkgs.dockerTools.buildLayeredImage {
                name = "reachy-cortex-sim-nix";
                tag = "latest";
                maxLayers = 64;
                contents = [
                  pkgs.dockerTools.usrBinEnv
                  pkgs.dockerTools.binSh
                  pkgs.dockerTools.caCertificates
                  pkgs.dockerTools.fakeNss
                  pkgs.bashInteractive
                  pkgs.coreutils
                  pkgs.findutils
                  pkgs.gnugrep
                  pkgs.gnused
                  pkgs.which
                  pkgs.procps
                  pkgs.curl
                  pkgs.git
                  pkgs.openssh
                  pkgs.xorg-server
                  pkgs.x11vnc
                  novncPkg
                  websockifyPkg
                  reachy-os-power-profile
                  patchelf_0_19_3
                  reachy-sim-venv
                  hermesPkg
                  reachy-sim-entrypoint
                ];
                extraCommands = ''
                  mkdir -p tmp var/tmp var/lib/reachy-sim root run home/pollen/.cache
                  chmod 1777 tmp var/tmp
                  ln -sfn ${pkgs.mesa} run/opengl-driver
                  ln -sfn /var/lib/reachy-sim/cache/reachy-cortex home/pollen/.cache/reachy-cortex
                '';
                config = {
                  Entrypoint = [ "${reachy-sim-entrypoint}/bin/reachy-sim-entrypoint" ];
                  Env = [
                    "PATH=${reachy-sim-entrypoint}/bin:${reachy-sim-venv}/bin:${hermesPkg}/bin:${reachy-os-power-profile}/bin:/bin:/usr/bin"
                    "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                    "MESA_OPENGL_DRIVER_DIR=${pkgs.mesa}"
                    "LIBGL_DRIVERS_PATH=${pkgs.mesa}/lib/dri"
                    "__GLX_VENDOR_LIBRARY_NAME=mesa"
                    "GI_TYPELIB_PATH=${giTypelibPath}"
                    "GST_PLUGIN_SYSTEM_PATH_1_0=${gstPluginPath}"
                    "LD_LIBRARY_PATH=${lib.makeLibraryPath simNativeLibs}"
                    "NOVNC_WEB_DIR=${novncPkg}/share/webapps/novnc"
                    "HERMES_HOME=/var/lib/reachy-sim/.hermes"
                    "HF_HOME=/var/lib/reachy-sim/cache/huggingface"
                    "HOME=/root"
                  ];
                  ExposedPorts = {
                    "6080/tcp" = { };
                    "6081/tcp" = { };
                    "8000/tcp" = { };
                    "8765/tcp" = { };
                    "18765/tcp" = { };
                  };
                  WorkingDir = "/var/lib/reachy-sim";
                };
              };

              n2c = nix2container.packages.${system}.nix2container;

              # 5-line NVIDIA CDI compatibility rootfs (/lib64 ld-linux, /sbin/ldconfig for CDI update-ldcache,
              # /usr/lib + /run/opengl-driver/lib runpath bridge for libcuda.so.620.70.06 / libnvidia-ml / libnvcuvid).
              nvidiaCdiRoot = pkgs.runCommand "nvidia-cdi-root" { } ''
                mkdir -p $out/usr/lib $out/usr/bin $out/sbin $out/lib64 $out/etc $out/run/opengl-driver $out/tmp $out/var/tmp
                chmod 1777 $out/tmp $out/var/tmp
                ln -sfn ${pkgs.glibc}/lib/ld-linux-x86-64.so.2 $out/lib64/ld-linux-x86-64.so.2
                ln -sfn ${pkgs.glibc.bin}/bin/ldconfig $out/sbin/ldconfig
                ln -sfn /usr/lib $out/run/opengl-driver/lib
                printf "/usr/lib\n" > $out/etc/ld.so.conf
              '';

              x86GpuPackages = lib.optionalAttrs (system == "x86_64-linux") (
                let
                  cudaPkgs = pkgs.cudaPackages_13;

                  beadsCli = pkgs.stdenv.mkDerivation {
                    pname = "beads-bd";
                    version = "1.4.0";
                    src = pkgs.fetchurl {
                      url = "https://github.com/gastownhall/beads/releases/download/v1.4.0/beads_1.4.0_linux_amd64.tar.gz";
                      hash = "sha256-qhXtBkWtVszM+xUtY2yIh3o7hxXFwMSlF9py2rC4HF0=";
                    };
                    sourceRoot = ".";
                    nativeBuildInputs = [ pkgs.autoPatchelfHook ];
                    buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
                    installPhase = ''
                      mkdir -p $out/bin
                      install -m 0755 bd $out/bin/bd
                    '';
                  };

                  podmanRemoteShim = pkgs.writeShellScriptBin "podman" ''
                    if [ -n "''${CONTAINER_HOST:-}" ]; then
                      exec ${pkgs.podman}/bin/podman --remote "$@"
                    fi
                    exec ${pkgs.podman}/bin/podman "$@"
                  '';

                  bigsCorePython = pkgs.python312.withPackages (ps: [ ps.pyyaml ]);

                  reachy-llamacpp = cudaPkgs.backendStdenv.mkDerivation {
                    pname = "reachy-llamacpp";
                    version = "head-4a32c88f";
                    src = llama-cpp;
                    enableParallelBuilding = true;
                    nativeBuildInputs = [
                      pkgs.cmake
                      pkgs.ninja
                      pkgs.pkg-config
                      pkgs.autoAddDriverRunpath
                      cudaPkgs.cuda_nvcc
                    ];
                    buildInputs = [
                      cudaPkgs.cuda_cudart
                      cudaPkgs.cuda_nvml_dev
                      cudaPkgs.libcublas
                      cudaPkgs.cccl
                    ];
                    cmakeFlags = [
                      "-DGGML_CUDA=ON"
                      "-DCMAKE_CUDA_ARCHITECTURES=86"
                      "-DGGML_CUDA_FA_ALL_QUANTS=ON"
                      "-DGGML_NATIVE=OFF"
                      "-DLLAMA_CURL=OFF"
                      "-DLLAMA_BUILD_SERVER=ON"
                      "-DLLAMA_BUILD_TESTS=OFF"
                      "-DLLAMA_BUILD_EXAMPLES=OFF"
                      "-DLLAMA_BUILD_COMMIT=4a32c88fe947"
                      "-DBUILD_SHARED_LIBS=ON"
                    ];
                  };

                  llamacppRuntimeLibPath = lib.makeLibraryPath [
                    reachy-llamacpp
                    pkgs.stdenv.cc.cc.lib
                    cudaPkgs.cuda_cudart
                    cudaPkgs.libcublas
                  ];

                  llamacppEntrypoint = pkgs.writeShellScriptBin "llamacpp-entrypoint" ''
                    case "''${1:-}" in
                      llama-server|llama-cli|sh|bash|/*) exec "$@" ;;
                      *) exec ${reachy-llamacpp}/bin/llama-server "$@" ;;
                    esac
                  '';

                  reachyCortexEntrypoint = pkgs.writeShellScriptBin "reachy-cortex-entrypoint" ''
                    case "''${1:-}" in
                      reachy-*|rishi|python*|sh|bash|curl|/*) exec "$@" ;;
                      *) exec ${reachy-cortex}/bin/reachy-cortex-router "$@" ;;
                    esac
                  '';

                  bigsCoreEntrypoint = pkgs.writeShellScriptBin "bigs-core-entrypoint" ''
                    case "''${1:-}" in
                      bigsctl|bigs-core-healthcheck|podman|bd|systemctl|python*|sh|bash|/*) exec "$@" ;;
                      *) exec ${bigs-core-pkg}/bin/bigsctl "$@" ;;
                    esac
                  '';

                  reachy-llamacpp-oci = n2c.buildImage {
                    name = "localhost/reachy-llamacpp";
                    tag = "stable";
                    maxLayers = 32;
                    copyToRoot = pkgs.buildEnv {
                      name = "reachy-llamacpp-root";
                      paths = [
                        pkgs.dockerTools.usrBinEnv
                        pkgs.dockerTools.binSh
                        pkgs.dockerTools.caCertificates
                        nvidiaCdiRoot
                        pkgs.coreutils
                        pkgs.bashInteractive
                        reachy-llamacpp
                        llamacppEntrypoint
                      ];
                      pathsToLink = [ "/bin" "/sbin" "/etc" "/usr" "/lib64" "/run" "/tmp" "/var" ];
                    };
                    config = {
                      Env = [
                        "PATH=${llamacppEntrypoint}/bin:${reachy-llamacpp}/bin:${pkgs.coreutils}/bin:${pkgs.bashInteractive}/bin:/usr/bin:/bin:/sbin"
                        "LD_LIBRARY_PATH=/usr/lib:/run/opengl-driver/lib:${llamacppRuntimeLibPath}"
                        "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                      ];
                      Entrypoint = [ "${llamacppEntrypoint}/bin/llamacpp-entrypoint" ];
                    };
                  };

                  reachy-cortex-oci = n2c.buildImage {
                    name = "localhost/reachy-cortex";
                    tag = "stable";
                    maxLayers = 48;
                    copyToRoot = pkgs.buildEnv {
                      name = "reachy-cortex-root";
                      paths = [
                        pkgs.dockerTools.usrBinEnv
                        pkgs.dockerTools.binSh
                        pkgs.dockerTools.caCertificates
                        nvidiaCdiRoot
                        pkgs.coreutils
                        pkgs.bashInteractive
                        pkgs.curl
                        reachy-cortex
                        rishi
                        reachy-vision
                        speech-to-speech-src
                        reachy-mini-src
                        reachy-conversation-app-src
                        reachy-speech-src
                        reachy-motion-src
                        reachyCortexEntrypoint
                      ];
                      pathsToLink = [ "/bin" "/sbin" "/etc" "/usr" "/lib64" "/run" "/tmp" "/var" "/share" ];
                    };
                    config = {
                      Env = [
                        "PATH=${reachyCortexEntrypoint}/bin:${reachy-cortex}/bin:${rishi}/bin:${reachy-vision}/bin:${pkgs.curl}/bin:${pkgs.coreutils}/bin:${pkgs.bashInteractive}/bin:/usr/bin:/bin"
                        "LD_LIBRARY_PATH=/usr/lib:/run/opengl-driver/lib:${lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.gst_all_1.gstreamer pkgs.gst_all_1.gst-plugins-base ]}"
                        "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                      ];
                      Entrypoint = [ "${reachyCortexEntrypoint}/bin/reachy-cortex-entrypoint" ];
                    };
                  };

                  bigs-core-oci = n2c.buildImage {
                    name = "localhost/bigs-core";
                    tag = "stable";
                    maxLayers = 32;
                    copyToRoot = pkgs.buildEnv {
                      name = "bigs-core-root";
                      paths = [
                        pkgs.dockerTools.usrBinEnv
                        pkgs.dockerTools.binSh
                        pkgs.dockerTools.caCertificates
                        pkgs.dockerTools.fakeNss
                        nvidiaCdiRoot
                        pkgs.coreutils
                        pkgs.bashInteractive
                        pkgs.systemd
                        pkgs.util-linux
                        pkgs.uv
                        pkgs.podman-compose
                        beadsCli
                        podmanRemoteShim
                        bigsCorePython
                        bigs-core-pkg
                        bigsCoreEntrypoint
                      ];
                      pathsToLink = [ "/bin" "/sbin" "/etc" "/usr" "/lib64" "/run" "/tmp" "/var" ];
                    };
                    config = {
                      Env = [
                        "PATH=${bigsCoreEntrypoint}/bin:${bigs-core-pkg}/bin:${podmanRemoteShim}/bin:${pkgs.podman-compose}/bin:${bigsCorePython}/bin:${beadsCli}/bin:${pkgs.uv}/bin:${pkgs.systemd}/bin:${pkgs.util-linux}/bin:${pkgs.coreutils}/bin:${pkgs.bashInteractive}/bin:/home/danny/.local/bin:/usr/bin:/bin"
                        "BIGS_CATALOG_PATH=${bigs-core-pkg}/share/bigs-core/catalog.yaml"
                        "BIGS_RECEIPTS_DIR=/srv/bigs-runtime/workspaces/services/bigs-core/receipts"
                        "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                      ];
                      Entrypoint = [ "${bigsCoreEntrypoint}/bin/bigs-core-entrypoint" ];
                    };
                  };
                in
                {
                  inherit
                    beadsCli
                    reachy-llamacpp
                    reachy-llamacpp-oci
                    reachy-cortex-oci
                    bigs-core-oci
                    ;
                }
              );
            in
            {
              inherit
                reachy-os-power-profile
                reachy-speech
                reachy-motion
                reachy-sim-venv
                reachy-sim-entrypoint
                reachy-cortex-sim-oci
                ;
            }
            // x86GpuPackages
          );
        in
        {
          default = reachy-cortex;
          inherit
            reachy-cortex
            rishi
            reachy-vision
            reachy-speech-src
            reachy-conversation-app-src
            speech-to-speech-src
            reachy-mini-src
            bigs-core-pkg
            reachy-motion-src
            ;
          hermes-agent = hermesPkg;
          patchelf = patchelf_0_19_3;
        }
        // linuxPackages
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.python312
              pkgs.uv
              pkgs.ruff
              pkgs.git
              pkgs.curl
              self.packages.${system}.reachy-cortex
              self.packages.${system}.rishi
              hermes-agent.packages.${system}.minimal
            ];
          };
        }
      );
    };
}
