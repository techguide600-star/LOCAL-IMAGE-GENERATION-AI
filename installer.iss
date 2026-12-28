[Setup]
AppId={{8D6B5F61-2C9C-4E19-B73E-6B9A3A0E4C11}
AppName=SparkLocal Offline AI
AppVersion=1.5.0
AppVerName=SparkLocal Offline AI 1.5.0 (3D GPU Studio)
AppPublisher=SparkLocal
DefaultDirName=D:\SparkLocal\App
DefaultGroupName=SparkLocal Offline AI
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=D:\SparkLocal\release
OutputBaseFilename=SparkLocal-Setup
DiskSpanning=yes
DiskSliceSize=1950000000
SlicesPerDisk=1
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern dark polar hidebevels includetitlebar
WizardSizePercent=135,130
WizardBackColor=#070811
WizardBackImageFile=installer_assets\wizard_bg.png
WizardBackImageOpacity=155
WizardImageFile=installer_assets\wizard_side.png
WizardImageBackColor=#070811
WizardImageOpacity=245
WizardSmallImageFile=installer_assets\wizard_small.png
SetupIconFile=installer_assets\sparklocal.ico
UninstallDisplayIcon={app}\SparkLocal.exe
DisableWelcomePage=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupWindowTitle=SparkLocal AI Studio - 3D Offline Installer
WelcomeLabel1=SparkLocal AI Studio 1.5
WelcomeLabel2=Install your 100% Offline 3D GPU AI Workspace on Windows.%n%nIncluded Modules:%n  + Offline LLM Chat (Qwen2.5 7B / 1.5B + Gemma 3 12B)%n  + RealVisXL V5.0 & FLUX.1 Image Studio + FaceDetailer%n  + ACE-Step 3.5B Offline Song & Vocal Studio%n  + Real-Time Emotional Voice Chat & APK App Builder%n  + Industry SFT + DPO CUDA LoRA Training Studio
FinishedHeadingLabel=SparkLocal AI Studio is Ready
FinishedLabelNoIcons=SparkLocal Offline AI has finished installing on your computer.
FinishedLabel=SparkLocal Offline AI has been installed with full offline GPU engines and AI models.%n%nLaunch anytime from your Desktop or Start Menu shortcut.

[Types]
Name: "full"; Description: "Full All-in-One AI Studio (Recommended — App + Runtimes + All Models)"
Name: "core"; Description: "Core App + GPU Runtimes Only (No Pre-bundled AI Weights)"
Name: "custom"; Description: "Custom Installation"; Flags: iscustom

[Components]
Name: "core"; Description: "SparkLocal 3D App & GPU Runtimes (llama.cpp, sd.cpp, CUDA Python)"; Types: full core custom; Flags: fixed
Name: "models_chat"; Description: "Offline Chat LLMs (Qwen2.5 7B, Gemma 3 12B, Qwen2.5 1.5B)"; Types: full custom
Name: "models_image"; Description: "Photorealistic Image Studio (RealVisXL V5.0, FLUX.1-Krea, Kontext, 4x-UltraSharp, FaceDetailer)"; Types: full custom
Name: "models_audio"; Description: "Music & Voice Studio (ACE-Step 3.5B, Kokoro-82M, Whisper, Chatterbox)"; Types: full custom

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Core Application & GPU Inference Runtimes (compressed)
Source: "D:\SparkLocal\dist\SparkLocal\*"; DestDir: "{app}"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\llama\*"; DestDir: "{app}\runtime\llama"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\sd\*"; DestDir: "{app}\runtime\sd"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\py312\*"; DestDir: "{app}\runtime\py312"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\cuda_shared\*"; DestDir: "{app}\runtime\cuda_shared"; Components: core; Excludes: "__pycache__,*.pyc,*.lib"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\music_venv\*"; DestDir: "{app}\runtime\music_venv"; Components: core; Excludes: "__pycache__,*.pyc,*.lib"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\voice_venv\*"; DestDir: "{app}\runtime\voice_venv"; Components: core; Excludes: "__pycache__,*.pyc,*.lib"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\runtime\ACE-Step\*"; DestDir: "{app}\runtime\ACE-Step"; Components: core; Excludes: ".git,__pycache__,assets,zh_lora_dataset"; Flags: ignoreversion recursesubdirs createallsubdirs

; Pre-bundled AI Models (stored uncompressed for fast setup build & instant target disk extraction)
Source: "D:\SparkLocal\models\*.gguf"; DestDir: "{app}\models"; Components: models_chat; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\image\*.safetensors"; DestDir: "{app}\models\image"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\image\*.gguf"; DestDir: "{app}\models\image"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\upscalers\*"; DestDir: "{app}\models\upscalers"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\face\*"; DestDir: "{app}\models\face"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\edit\*.safetensors"; DestDir: "{app}\models\edit"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\edit\*.gguf"; DestDir: "{app}\models\edit"; Components: models_image; Flags: ignoreversion nocompression
Source: "D:\SparkLocal\models\music\*"; DestDir: "{app}\models\music"; Components: models_audio; Excludes: "*.safetensors"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\models\music\*.safetensors"; DestDir: "{app}\models\music"; Components: models_audio; Flags: ignoreversion recursesubdirs createallsubdirs nocompression
Source: "D:\SparkLocal\models\voice\*"; DestDir: "{app}\models\voice"; Components: models_audio; Excludes: "*.safetensors,*.pt,*.bin"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\SparkLocal\models\voice\*.safetensors"; DestDir: "{app}\models\voice"; Components: models_audio; Flags: ignoreversion recursesubdirs createallsubdirs nocompression
Source: "D:\SparkLocal\models\voice\*.pt"; DestDir: "{app}\models\voice"; Components: models_audio; Flags: ignoreversion recursesubdirs createallsubdirs nocompression
Source: "D:\SparkLocal\models\voice\*.bin"; DestDir: "{app}\models\voice"; Components: models_audio; Flags: ignoreversion recursesubdirs createallsubdirs nocompression

[Icons]
Name: "{group}\SparkLocal Offline AI"; Filename: "{app}\SparkLocal.exe"; IconFilename: "{app}\SparkLocal.exe"
Name: "{group}\Uninstall SparkLocal Offline AI"; Filename: "{uninstallexe}"
Name: "{autodesktop}\SparkLocal Offline AI"; Filename: "{app}\SparkLocal.exe"; IconFilename: "{app}\SparkLocal.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SparkLocal.exe"; Description: "{cm:LaunchProgram,SparkLocal Offline AI}"; Flags: nowait postinstall skipifsilent

[Code]
var
  BrandAccentLabel: TNewStaticText;

procedure InitializeWizard();
begin
  WizardForm.WelcomeLabel1.Font.Color := $00FFFFFF;
  WizardForm.WelcomeLabel1.Font.Size := 20;
  WizardForm.WelcomeLabel1.Font.Style := [fsBold];
  WizardForm.WelcomeLabel2.Font.Color := $00E8D4C4;
  WizardForm.WelcomeLabel2.Font.Size := 10;

  WizardForm.FinishedHeadingLabel.Font.Color := $00FFFFFF;
  WizardForm.FinishedHeadingLabel.Font.Size := 20;
  WizardForm.FinishedHeadingLabel.Font.Style := [fsBold];
  WizardForm.FinishedLabel.Font.Color := $00E8D4C4;

  WizardForm.PageNameLabel.Font.Color := $00FFFFFF;
  WizardForm.PageNameLabel.Font.Style := [fsBold];
  WizardForm.PageDescriptionLabel.Font.Color := $00F4B88B;

  BrandAccentLabel := TNewStaticText.Create(WizardForm);
  BrandAccentLabel.Parent := WizardForm;
  BrandAccentLabel.Left := ScaleX(20);
  BrandAccentLabel.Top := WizardForm.NextButton.Top + ScaleY(6);
  BrandAccentLabel.Caption := 'SPARKLOCAL  |  3D OFFLINE GPU ENGINE';
  BrandAccentLabel.Font.Color := $00F498A8;
  BrandAccentLabel.Font.Size := 8;
  BrandAccentLabel.Font.Style := [fsBold];
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  CfgPath: String;
  VoiceCfgPath: String;
  Content: String;
begin
  if CurStep = ssPostInstall then
  begin
    CfgPath := ExpandConstant('{app}\runtime\music_venv\pyvenv.cfg');
    VoiceCfgPath := ExpandConstant('{app}\runtime\voice_venv\pyvenv.cfg');
    Content :=
      'home = ' + ExpandConstant('{app}\runtime\py312\cpython-3.12.9-windows-x86_64-none') + #13#10 +
      'implementation = CPython' + #13#10 +
      'uv = 0.14.0' + #13#10 +
      'version_info = 3.12.9' + #13#10 +
      'python-version = 3.12' + #13#10 +
      'include-system-site-packages = false' + #13#10 +
      'relocatable = true' + #13#10;
    SaveStringToFile(CfgPath, Content, False);
    SaveStringToFile(VoiceCfgPath, Content, False);
  end;
end;
