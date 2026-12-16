; Inno Setup 6 script for Vii Assistant (Windows frontend)
; Build via: scripts/build_windows.ps1
; Or directly: iscc /DAppVersion=0.1.0 /DDistDir=path\to\dist\vii-assistant /DOutputDir=path\to\out deploy\vii-assistant.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef DistDir
  #define DistDir "..\dist\vii-assistant"
#endif

#ifndef OutputDir
  #define OutputDir "..\dist\installer"
#endif

#ifndef CompressionMode
  #define CompressionMode "lzma2/ultra64"
#endif

#ifndef SolidComp
  #define SolidComp "yes"
#endif

#define AppName "Vii Assistant"
#define AppExeName "vii-assistant.exe"
#define AppPublisher "Vii"

[Setup]
AppId={{8D4F6A2E-5C31-4B9E-9A7D-2F1C8E4B6A10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Per-user install by default (no UAC admin prompt); allows admin override if desired
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=vii-assistant-setup-{#AppVersion}
Compression={#CompressionMode}
SolidCompression={#SolidComp}
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppName}
SetupIconFile=vii-assistant.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "autostart"; Description: "Start {#AppName} automatically when I sign in to Windows"; GroupDescription: "Startup:"; Flags: unchecked

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "ViiAssistant"; ValueData: """{app}\{#AppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
