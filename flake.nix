{
  description = "CLI for Caelestia dots";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

    caelestia-lib = {
      url = "github:caelestia-dots/lib";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    caelestia-shell = {
      url = "github:caelestia-dots/shell";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.caelestia-cli.follows = "";
      inputs.caelestia-lib.follows = "caelestia-lib";
    };
  };

  outputs = {
    self,
    nixpkgs,
    ...
  } @ inputs: let
    inherit (nixpkgs.lib) genAttrs platforms lists systems;

    pkgsOf = nixpkgs.legacyPackages;
    systems' = lists.intersectLists platforms.linux systems.flakeExposed;
    eachSystem = genAttrs systems';
  in {
    formatter = eachSystem (system: pkgsOf.${system}.alejandra);

    packages = eachSystem (system: let
      pkgs = pkgsOf.${system};
    in rec {
      caelestia-cli = pkgs.callPackage ./default.nix {
        rev = self.rev or self.dirtyRev;
        stdenv = pkgs.clangStdenv;
        caelestia-lib = inputs.caelestia-lib.packages.${system}.default;
        caelestia-shell = inputs.caelestia-shell.packages.${system}.default;
      };
      with-shell = caelestia-cli.override {withShell = true;};
      debug = caelestia-cli.override {debug = true;};
      default = caelestia-cli;
    });

    devShells = eachSystem (system: {
      default = let
        pkgs = pkgsOf.${system};
        cli = self.packages.${system}.caelestia-cli;
        mkShell = pkgs.mkShell.override {stdenv = cli.stdenv;};
      in
        mkShell {
          inputsFrom = [cli];
          packages = with pkgs; [clazy ccache];
        };
    });
  };
}
