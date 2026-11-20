; Inno Setup script: builds AgenticAI-Setup-<version>.exe from the PyInstaller bundle.
;
;   python build_exe.py                       (on Windows; creates dist\agentic-ai\)
;   iscc packaging\installer.iss              (Inno Setup 6, https://jrsoftware.org/isinfo.php)
;
; Installs to Program Files, adds Start-menu + optional desktop shortcuts that open the
; web UI, and an uninstaller. User data lives in %LOCALAPPDATA%\AgenticAI.

#define AppName "Agentic AI"
#define AppVersion GetEnv("APP_VERSION") == "" ? "3.1.0" : GetEnv("APP_VERSION")
#define AppExe "agentic-ai.exe"

[Setup]
AppId={{7C1B4C62-3A2E-4F1A-9D2B-AGENTICAI0001}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Agentic AI
DefaultDirName={autopf}\AgenticAI
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
OutputDir=..\dist
OutputBaseFilename=AgenticAI-Setup-{#AppVersion}
SetupIconFile=agentic-ai.ico
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "setupmodels"; Description: "Download the AI models now (about 2.5 GB, needed once; otherwise downloaded on first use)"; GroupDescription: "First-time setup:"

[Files]
Source: "..\dist\agentic-ai\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "app"; WorkingDir: "{app}"
Name: "{group}\{#AppName} (terminal)"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{group}\Download models (setup)"; Filename: "{app}\{#AppExe}"; Parameters: "setup"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "app"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Parameters: "setup"; Description: "Downloading models..."; Flags: postinstall nowait skipifsilent; Tasks: setupmodels
Filename: "{app}\{#AppExe}"; Parameters: "app"; Description: "Launch {#AppName}"; Flags: postinstall nowait skipifsilent unchecked

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
