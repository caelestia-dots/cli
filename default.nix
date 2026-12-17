{
  rev,
  lib,
  stdenv,
  cmake,
  ninja,
  qt6,
  ftxui,
  wl-clipboard,
  cliphist,
  fuzzel,
  xdg-utils,
  caelestia-lib,
  caelestia-shell,
  debug ? false,
  withShell ? false,
}: let
  version = "1.0.0";

  runtimeDeps =
    [
      wl-clipboard
      cliphist
      fuzzel
      xdg-utils
    ]
    ++ caelestia-lib.runtimeDeps
    ++ lib.optional withShell caelestia-shell;
in
  stdenv.mkDerivation {
    inherit version;
    pname = "caelestia-cli${lib.optionalString debug "-debug"}";
    src = ./.;

    nativeBuildInputs = [cmake ninja qt6.wrapQtAppsHook];
    buildInputs = [caelestia-lib qt6.qtbase qt6.qtwayland qt6.qtimageformats ftxui];

    cmakeBuildType =
      if debug
      then "Debug"
      else "RelWithDebInfo";

    cmakeFlags = [
      (lib.cmakeFeature "VERSION" version)
      (lib.cmakeFeature "GIT_REVISION" rev)
      (lib.cmakeFeature "DISTRIBUTOR" "nix-flake")
    ];

    dontStrip = debug;

    prePatch = ''
      # Replace qs config call with nix shell pkg bin
      substituteInPlace src/shell/shellimpl.cpp \
        --replace-fail 'QStringList{ u"-c"_s, u"caelestia"_s } + args' 'args' \
        --replace-fail 'u"qs"_s' 'u"caelestia-shell"_s'
      substituteInPlace src/main.cpp \
        --replace-fail 'u"qs"_s' 'u"caelestia-shell"_s'
    '';

    qtWrapperArgs = [
      "--prefix PATH : ${lib.makeBinPath runtimeDeps}"
      "--prefix XDG_DATA_DIRS : ${lib.makeSearchPath "share" ([caelestia-lib] ++ lib.optional withShell caelestia-shell)}"
    ];

    postFixup = ''
      for helper in $out/lib/caelestia/bin/*; do
        wrapQtApp "$helper"
      done
    '';

    passthru = {
      inherit stdenv;
    };

    meta = {
      description = "The official CLI for Caelestia";
      homepage = "https://github.com/caelestia-dots/cli";
      license = lib.licenses.gpl3Only;
      mainProgram = "caelestia";
      platforms = lib.platforms.linux;
    };
  }
