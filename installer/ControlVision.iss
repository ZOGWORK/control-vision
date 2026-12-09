; Inno Setup 6 script for the Windows installer. scripts/build_windows.ps1 compiles it after the one-folder build:
;   ISCC.exe /DAppVersion=<version> /DSourceCommit=<12 chars> installer\ControlVision.iss
; It installs for the current user only (no administrator prompt) into %LOCALAPPDATA%\Programs\Control Vision,
; adds Control Vision to the Start menu (so Windows search finds it by typing its name), an optional desktop
; shortcut and an entry in Settings > Apps for uninstalling. The user's projects and models live in
; %LOCALAPPDATA%\Control Vision, a different folder, so upgrading or uninstalling never touches them.

#ifndef AppVersion
  #error Pass /DAppVersion=<version>
#endif
#ifndef Variant
  #define Variant ""
#endif
#ifndef SourceCommit
  #define SourceCommit "local"
#endif

#define AppName "Control Vision"
#define AppExe "ControlVision.exe"

[Setup]
; Never change AppId: Windows uses it to recognise an upgrade of the same app.
AppId={{6F1C2B9E-4D7A-4E2B-9C3F-8A5D1E7B2C40}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=ZOGWORK
AppPublisherURL=https://github.com/ZOGWORK/control-vision
AppSupportURL=https://github.com/ZOGWORK/control-vision/issues
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} installer
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
DisableReadyPage=yes
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
SetupIconFile=..\control_vision\assets\brand\control-vision.ico
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; Close a running copy before replacing its files, and start it again afterwards.
CloseApplications=yes
RestartApplications=no
Compression=lzma2/fast
SolidCompression=no
OutputDir=..\dist
OutputBaseFilename=ControlVision-Setup-{#AppVersion}{#Variant}-{#SourceCommit}

[Tasks]
Name: "desktopicon"; Description: "Add a desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; An upgrade replaces the bundled libraries wholesale, so files a newer build no longer ships do not linger.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\ControlVision\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
; A shortcut directly in the Start menu's Programs folder: typing "Control Vision" in Start finds it.
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "Analyse FTC match and practice video"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Open {#AppName}"; Flags: nowait postinstall skipifsilent
