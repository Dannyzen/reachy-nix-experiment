{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.reachyMini;
in
{
  options.services.reachyMini = {
    enable = lib.mkEnableOption "Reachy Mini Wireless (CM4) / Lite declarative robotics & Reachy Cortex stack";

    variant = lib.mkOption {
      type = lib.types.enum [
        "wireless-cm4"
        "lite-usb"
      ];
      default = "wireless-cm4";
      description = "Hardware target: onboard Raspberry Pi CM4 (wireless-cm4) or external USB-C host (lite-usb).";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "pollen";
      description = "Unprivileged operator user running Reachy Mini and Hermes profiles.";
    };

    bigsNetbirdIp = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "WireGuard / mesh IP or hostname of the bigs RTX A6000 cortex host.";
    };

    realtimeWsUrl = lib.mkOption {
      type = lib.types.str;
      default = "ws://${cfg.bigsNetbirdIp}:8765/v1/realtime";
      description = "Primary Reachy Cortex /v1/realtime WebSocket endpoint.";
    };

    perceptionUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://${cfg.bigsNetbirdIp}:8766";
      description = "Primary Reachy Cortex WorldState & Neural Re-ID endpoint.";
    };

    embeddingUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://${cfg.bigsNetbirdIp}:8097/v1/embeddings";
      description = "Primary EmbeddingGemma-2 768-d /v1/embeddings endpoint for on-device ChromaDB.";
    };

    motionPlannerUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://${cfg.bigsNetbirdIp}:8102";
      description = "Generative 9-DoF flow-matching text-to-motion planner endpoint (:8102).";
    };

    backend = lib.mkOption {
      type = lib.types.enum [
        "bigs"
        "gemini-live"
      ];
      default = "bigs";
      description = "Brain backend: local GPU cortex ('bigs') or direct on-robot Gemini 4 Live ('gemini-live').";
    };

    seedFamilyEntities = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Seed Reachie and the 5-character Family Entity Cast under hermesHome on startup.";
    };

    hermesHome = lib.mkOption {
      type = lib.types.str;
      default = "/home/${cfg.user}/.hermes";
      description = "On-device Hermes directory storing active_profile, SOUL.md, reachy.json, and chroma-768.";
    };

    bluetoothSpeakerProfile = lib.mkOption {
      type = lib.types.str;
      default = "bose-soundlink-color-415859";
      description = "Default external Bluetooth Classic A2DP speaker preset.";
    };

    enableBluetoothSpeaker = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable automatic Bluetooth A2DP speaker routing while pinning XVF3800 4-mic capture.";
    };

    fallbackApSsid = lib.mkOption {
      type = lib.types.str;
      default = "reachy-mini-ap";
      description = "Anti-lockout fallback Wi-Fi AP SSID when primary Wi-Fi is unreachable.";
    };

    authorizedSshKeys = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "SSH public keys authorized for headless rescue over Wi-Fi, NetBird, or USB-C Ethernet.";
    };

    reachyCortexPackage = lib.mkOption {
      type = lib.types.package;
      description = "Unified reachy-cortex Nix package.";
    };

    rishiPackage = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      description = "Optional rishi client CLI Nix package.";
    };

    hermesPackage = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      description = "Optional NousResearch/hermes-agent Nix package.";
    };

    powerHelperPackage = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      description = "Optional reachy-os-power-profile kernel cpufreq/wlan0 helper package.";
    };
  };

  config = lib.mkIf cfg.enable (
    lib.mkMerge [
      # 1. Common Linux robotics, audio, anti-lockout, nix-ld, and systemd stack
      {
        # Anti-lockout: USB-C Ethernet dongle drivers + mDNS + OpenSSH
        boot.initrd.availableKernelModules = [
          "r8152"
          "ax88179_178a"
          "cdc_ether"
          "cdc_ncm"
          "usbnet"
        ];

        networking.networkmanager.enable = true;
        services.avahi = {
          enable = true;
          nssmdns4 = true;
          publish = {
            enable = true;
            addresses = true;
            workstation = true;
          };
        };

        services.openssh = {
          enable = true;
          settings.PermitRootLogin = "prohibit-password";
        };

        # Dynamic binary compatibility for Hugging Face Spaces Python apps & PyPI wheels
        programs.nix-ld = {
          enable = true;
          libraries = with pkgs; [
            stdenv.cc.cc.lib
            zlib
            libjpeg
            freetype
            lcms2
            libwebp
            openjpeg
            libtiff
            glib
            libGL
            libglvnd
            mesa
            glfw
            gst_all_1.gstreamer
            gst_all_1.gst-plugins-base
            gst_all_1.gst-plugins-good
            portaudio
            alsa-lib
            systemdLibs
            libusb1
          ];
        };

        # PipeWire low-latency audio + Bluetooth Classic BR/EDR A2DP + XVF3800 4-mic support
        security.rtkit.enable = true;
        services.pipewire = {
          enable = true;
          alsa.enable = true;
          pulse.enable = true;
          wireplumber.enable = true;
        };
        hardware.bluetooth = {
          enable = true;
          powerOnBoot = true;
        };

        # OS power-mode profiles (performance / balanced / power-saver) for 12.8 Wh LiFePO4 model
        services.power-profiles-daemon.enable = true;

        # NetBird P2P WireGuard mesh (wt0) to bigs cortex
        services.netbird.enable = true;

        # Protect Reachy Mini Lite WCH CH343 (1a86:55d3 @ 1 Mbaud) from ModemManager AT probing
        # and grant audio/serial access to Pollen Robotics Reachy Mini Audio (38fb:1001).
        services.udev.extraRules = ''
          ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ENV{ID_MM_DEVICE_IGNORE}="1", MODE="0660", GROUP="dialout", SYMLINK+="reachy-dynamixel"
          ATTRS{idVendor}=="38fb", ATTRS{idProduct}=="1001", MODE="0660", GROUP="audio"
        '';

        users.users.${cfg.user} = {
          isNormalUser = true;
          extraGroups = [
            "wheel"
            "dialout"
            "video"
            "audio"
            "i2c"
            "gpio"
            "networkmanager"
          ];
          openssh.authorizedKeys.keys = cfg.authorizedSshKeys;
        };

        # Keep 16 GB CM4 eMMC clean across atomic NixOS rollouts
        nix.gc = {
          automatic = true;
          dates = "weekly";
          options = "--delete-older-than 14d";
        };
        nix.settings.auto-optimise-store = true;

        environment.systemPackages =
          [
            cfg.reachyCortexPackage
            pkgs.alsa-utils
            pkgs.bluez
            pkgs.curl
            pkgs.i2c-tools
            pkgs.iw
            pkgs.libcamera
            pkgs.pipewire
            pkgs.v4l-utils
            pkgs.wireplumber
          ]
          ++ lib.optional (cfg.rishiPackage != null) cfg.rishiPackage
          ++ lib.optional (cfg.hermesPackage != null) cfg.hermesPackage
          ++ lib.optional (cfg.powerHelperPackage != null) cfg.powerHelperPackage;

        systemd.services.reachy-cortex-device = {
          description = "Reachy Cortex On-Device Embodied Voice, Vision, ChromaDB, Affect & Bluetooth Agent";
          after = [
            "network-online.target"
            "sound.target"
            "bluetooth.target"
          ];
          wants = [ "network-online.target" ];
          wantedBy = [ "multi-user.target" ];
          path = [
            cfg.reachyCortexPackage
            pkgs.alsa-utils
            pkgs.bluez
            pkgs.pipewire
            pkgs.wireplumber
          ] ++ lib.optional (cfg.powerHelperPackage != null) cfg.powerHelperPackage;
          serviceConfig = {
            User = cfg.user;
            Environment = [
              "XDG_RUNTIME_DIR=/run/user/1000"
              "HERMES_HOME=${cfg.hermesHome}"
            ];
            ExecStart =
              "${cfg.reachyCortexPackage}/bin/reachy-cortex-device "
              + "--backend ${lib.escapeShellArg cfg.backend} "
              + "--realtime-ws-url ${lib.escapeShellArg cfg.realtimeWsUrl} "
              + "--perception-url ${lib.escapeShellArg cfg.perceptionUrl} "
              + "--embedding-url ${lib.escapeShellArg cfg.embeddingUrl} "
              + "--motion-planner-url ${lib.escapeShellArg cfg.motionPlannerUrl} "
              + "--hermes-home ${lib.escapeShellArg cfg.hermesHome} "
              + "--speaker-profile ${lib.escapeShellArg cfg.bluetoothSpeakerProfile}"
              + lib.optionalString cfg.seedFamilyEntities " --seed-family-entities"
              + lib.optionalString (!cfg.enableBluetoothSpeaker) " --no-bluetooth-speaker";
            Restart = "on-failure";
            RestartSec = 3;
          };
        };
      }

      # 2. Reachy Mini Wireless (Raspberry Pi CM4 Rev 1.1) hardware ground-truth overlays & watchdog
      (lib.mkIf (cfg.variant == "wireless-cm4") {
        hardware.enableRedistributableFirmware = true;
        boot.loader.grub.enable = false;
        boot.loader.generic-extlinux-compatible.enable = true;

        # BCM2711 hardware watchdog has a strict 15-second hardware ceiling.
        systemd.watchdog = {
          runtimeTime = "10s";
          rebootTime = "15s";
        };

        # Exact verified /boot/firmware/config.txt parameters from physical Reachy Mini Wireless CM4:
        # - dtparam=ant2 selects external 2.79 dBi U.FL Wi-Fi patch antenna (critical for signal!)
        # - emc2301 I2C cooling fan on i2c_csi_dsi (55C..65C ramp)
        # - imx708 Camera Module 3 Wide on cam0/cam1
        # - uart3 (/dev/ttyAMA3 @ 1 Mbaud Dynamixel Protocol 2.0)
        # - i2c4 on pins 8/9 for BMI088 IMU
        # - otg_mode=1 enables BCM2711 xHCI USB host for 38fb:1001 Audio & USB-C Ethernet rescue
        environment.etc."reachy-mini/config.txt.reference".text = ''
          dtparam=i2c_arm=on
          auto_initramfs=1
          dtoverlay=vc4-kms-v3d
          max_framebuffers=2
          disable_fw_kms_setup=1
          arm_64bit=1
          disable_overscan=1
          arm_boost=1
          gpu_mem=256

          [cm4]
          otg_mode=1

          [cm5]
          dtoverlay=dwc2,dr_mode=host

          [all]
          dtoverlay=uart3
          enable_uart=1
          dtparam=ant2
          dtparam=i2c_vc=on
          dtoverlay=i2c-fan,emc2301,i2c_csi_dsi,midtemp=55000,maxtemp=65000
          dtoverlay=imx708,rotation=0,cam1
          dtoverlay=imx708,rotation=0,cam0
          dtoverlay=i2c4,pins_8_9=1
        '';
      })
    ]
  );
}
