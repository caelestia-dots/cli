function __caelestia_words
    for token in (commandline -xpc)[2..]
        string match -q -- '-*' $token; or echo $token
    end
end

function __caelestia_in
    set -l words (__caelestia_words)
    set -l depth (count $argv)
    test "$words[1..$depth]" = "$argv"
end

function __caelestia_at
    test "$(__caelestia_words)" = "$argv"
end

function __caelestia_ipc
    set -l words (__caelestia_words)
    set -l target
    caelestia shell ipc show 2>/dev/null | while read -l line
        if set -l match (string match -r '^target (\S+)' -- $line)
            set target $match[2]
            test (count $words) -eq 2; and echo $target
        else if test (count $words) -eq 3 -a "$target" = "$words[3]"
            string replace -rf '^\s*function (\w+)\((.*)\).*' '$1\t$2' -- $line
        end
    end
end

set -l complete complete -c caelestia
set -l seen '__fish_seen_subcommand_from'
set -l in '__caelestia_in'
set -l at '__caelestia_at'

# Disable file completions
$complete -f

# Global options
$complete -s 'h' -l 'help' -d 'Show help'
$complete -s 'j' -l 'json' -d 'Print machine-readable output'
$complete -n $at -s 'v' -l 'version' -d 'Print the current version'

# Subcommands
$complete -n $at -a 'shell' -d 'Manage the shell'
$complete -n $at -a 'toggle' -d 'Toggle a special workspace'
$complete -n $at -a 'app' -d 'Launch a default app'
$complete -n $at -a 'scheme' -d 'Manage the colour scheme'
$complete -n $at -a 'screenshot' -d 'Take a screenshot'
$complete -n $at -a 'record' -d 'Manage screen recording'
$complete -n $at -a 'clipboard' -d 'Clipboard history'
$complete -n $at -a 'emoji' -d 'Emoji/glyph utilities'
$complete -n $at -a 'font' -d 'Manage system fonts'
$complete -n $at -a 'wallpaper' -d 'Manage the wallpaper'
$complete -n $at -a 'install' -d 'Install Caelestia'
$complete -n $at -a 'update' -d 'Update Caelestia'
$complete -n $at -a 'edit' -d 'Edit your Caelestia configuration'

# Shell
$complete -n "$at shell" -a 'start' -d 'Start the shell'
$complete -n "$at shell" -a 'restart' -d 'Kill and restart the shell'
$complete -n "$at shell" -a 'stop' -d 'Kill the shell'
$complete -n "$at shell" -a 'log' -d 'Print the shell log'
$complete -n "$at shell" -a 'ipc' -d 'Send a message to the shell, or list IPC commands'

for command in start restart
    $complete -n "$in shell $command" -s 'd' -l 'daemon' -d 'Start the shell detached'
end
for command in start restart log
    $complete -n "$in shell $command" -l 'log-rules' -d 'Log rules to apply' -r
end

$complete -n "$in shell ipc" -a '(__caelestia_ipc)'

# Toggles
set -l commands communication music specialws sysmon todo
$complete -n "$at toggle" -a "$commands" -d 'workspace'

# App
set -l commands shell terminal browser editor fileExplorer audioSettings
$complete -n "$at app" -a "$commands" -d 'app'
$complete -n "$at app" -s 'e' -l 'exec' -d 'Run args as a command in a terminal'
$complete -n "$in app && test (count (__caelestia_words)) -gt 1" -F

# Scheme
$complete -n "$at scheme" -a 'list' -d 'List available schemes'
$complete -n "$at scheme" -a 'get' -d 'Get scheme properties'
$complete -n "$at scheme" -a 'set' -d 'Set the current scheme'
$complete -n "$at scheme" -a 'random' -d 'Switch to a random scheme'

$complete -n "$in scheme list" -s 'n' -l 'names' -d 'List scheme names'
$complete -n "$in scheme list" -s 'f' -l 'flavours' -d 'List scheme flavours'
$complete -n "$in scheme list" -s 'm' -l 'modes' -d 'List scheme modes'

$complete -n "$in scheme get" -s 'n' -l 'name' -d 'Print the current scheme name'
$complete -n "$in scheme get" -s 'f' -l 'flavour' -d 'Print the current scheme flavour'
$complete -n "$in scheme get" -s 'm' -l 'mode' -d 'Print the current scheme mode'

$complete -n "$in scheme set" -s 'n' -l 'name' -d 'The name of the scheme to switch to' -xa '(caelestia scheme list -n)'
$complete -n "$in scheme set" -s 'f' -l 'flavour' -d 'The flavour to switch to' -xa '(caelestia scheme list -f)'
$complete -n "$in scheme set" -s 'm' -l 'mode' -d 'The mode to switch to' -xa 'dark light'

# Screenshot
set -l targets screen region
$complete -n "$in screenshot && not $seen $targets" -a "$targets" -d 'target'
$complete -n "$in screenshot" -s 'g' -l 'geometry' -d "Capture a fixed region ('X,Y WxH')" -x
$complete -n "$in screenshot" -s 's' -l 'save' -d 'Save to a path' -rF
$complete -n "$in screenshot" -s 'e' -l 'edit' -d 'Annotate the captured image'
$complete -n "$in screenshot" -s 'c' -l 'clipboard' -d 'Copy to clipboard'
$complete -n "$in screenshot" -s 'q' -l 'quiet' -d "Don't send a notification"

# Record
$complete -n "$at record" -a 'start' -d 'Start a recording'
$complete -n "$at record" -a 'toggle' -d 'Start a recording, or stop the current one'
$complete -n "$at record" -a 'stop' -d 'Stop the recording'
$complete -n "$at record" -a 'pause' -d 'Pause the recording'
$complete -n "$at record" -a 'resume' -d 'Resume the recording'
$complete -n "$at record" -a 'toggle-pause' -d 'Pause or resume the recording'

for command in start toggle stop pause resume toggle-pause
    $complete -n "$in record $command" -s 'q' -l 'quiet' -d "Don't send a notification"
end
for command in start toggle
    $complete -n "$in record $command && not $seen $targets" -a "$targets" -d 'target'
    $complete -n "$in record $command" -s 'g' -l 'geometry' -d "Record a fixed region ('X,Y WxH')" -x
    $complete -n "$in record $command" -s 's' -l 'sound' -d 'Record audio'
    $complete -n "$in record $command" -s 'c' -l 'clipboard' -d 'Copy the recording path to the clipboard'
end

# Clipboard
$complete -n "$at clipboard" -a 'pick' -d 'Open the clipboard history picker'
$complete -n "$at clipboard" -a 'delete' -d 'Delete entries from the clipboard history'

# Emoji
$complete -n "$at emoji" -a 'list' -d 'Print the emoji/glyph data'
$complete -n "$at emoji" -a 'pick' -d 'Open the emoji/glyph picker'

# Font
set -l font_targets fontconfig gtk qt foot fuzzel hypr shell discord zed vscode firefox

$complete -n "$at font" -a 'get' -d 'Print the current font families'
$complete -n "$at font" -a 'set' -d 'Set the UI and monospace font families'
$complete -n "$at font" -a 'apply' -d 'Apply the saved fonts to system targets'
$complete -n "$at font" -a 'hook' -d 'Update a font role and apply it'
$complete -n "$at font" -a 'targets' -d 'List supported targets'

$complete -n "$in font get" -s 'u' -l 'ui' -d 'Print the UI font'
$complete -n "$in font get" -s 'm' -l 'mono' -d 'Print the monospace font'

$complete -n "$in font set" -s 'u' -l 'ui' -d 'The UI font family' -x
$complete -n "$in font set" -s 'm' -l 'mono' -d 'The monospace font family' -x
$complete -n "$in font set" -s 't' -l 'target' -d 'Only apply to a single target' -xa "$font_targets"
$complete -n "$in font set" -l 'no-apply' -d 'Save without applying to targets'
$complete -n "$in font set" -l 'skip-shell' -d 'Do not update shell.json'
$complete -n "$in font set" -l 'dry-run' -d 'Do not write files or run commands'

$complete -n "$in font apply" -s 't' -l 'target' -d 'Only apply to a single target' -xa "$font_targets"
$complete -n "$in font apply" -l 'skip-shell' -d 'Do not update shell.json'
$complete -n "$in font apply" -l 'dry-run' -d 'Do not write files or run commands'

$complete -n "$in font hook && test (count (__caelestia_words)) -eq 2" -a 'ui mono' -d 'Font role'

# Wallpaper
$complete -n "$at wallpaper" -a 'get' -d 'Print the current wallpaper path'
$complete -n "$at wallpaper" -a 'set' -d 'Switch to a wallpaper'
$complete -n "$at wallpaper" -a 'random' -d 'Switch to a random wallpaper'

$complete -n "$in wallpaper set" -F
$complete -n "$in wallpaper random" -a '(__fish_complete_directories)'
for command in set random
    $complete -n "$in wallpaper $command" -l 'smart' -d 'Pick the scheme mode and flavour from the wallpaper'
    $complete -n "$in wallpaper $command" -l 'no-smart' -d 'Do not pick the scheme mode or flavour from the wallpaper'
    $complete -n "$in wallpaper $command" -l 'smart-mode' -d 'Pick the scheme mode from the wallpaper'
    $complete -n "$in wallpaper $command" -l 'no-smart-mode' -d 'Do not pick the scheme mode from the wallpaper'
    $complete -n "$in wallpaper $command" -l 'smart-flavour' -d 'Pick the scheme flavour from the wallpaper'
    $complete -n "$in wallpaper $command" -l 'no-smart-flavour' -d 'Do not pick the scheme flavour from the wallpaper'
end

# Install
$complete -n "$in install" -l 'source' -d 'Use a custom dots source' -x
$complete -n "$in install" -l 'branch' -d 'Use a custom dots branch' -x
$complete -n "$in install" -l 'config' -d 'A JSON file with the config to install' -rF
$complete -n "$in install" -l 'no-backup' -d 'Do not back up the files to overwrite'
$complete -n "$in install" -l 'no-upgrade' -d 'Do not upgrade system packages'
$complete -n "$in install" -l 'noconfirm' -d 'Use defaults for all prompts'

# Update
$complete -n "$in update" -l 'source' -d 'Move to another dots source' -x
$complete -n "$in update" -l 'branch' -d 'Move to another dots branch' -x
$complete -n "$in update" -l 'no-upgrade' -d 'Do not upgrade system packages'
$complete -n "$in update" -l 'noconfirm' -d 'Use defaults for all prompts'

# Edit
$complete -n "$in edit" -l 'config' -d 'A JSON file with the new config' -rF
$complete -n "$in edit" -l 'noconfirm' -d 'Use defaults for all prompts'
