const state = {
  workspace: "chat",
  mode: "auto",
  imgMode: "generate",
  messages: [],
  voiceMessages: [],
  voiceState: "idle",
  voiceAutoLoop: true,
  voiceAbortController: null,
  voiceMicStream: null,
  voiceRecorder: null,
  voiceAnimFrame: null,
  voiceAudioCtx: null,
  voiceMediaSource: null,
  voicePlayAnalyser: null,
  voiceSessionActive: false,
  streaming: false,
  generatingImage: false,
  generatingMusic: false,
  buildingApp: false,
  appRefineMode: false,
  currentAppMeta: null,
  adbConnected: false,
  trainingActive: false,
  trainLossPoints: [],
  identityEditEnabled: localStorage.getItem("sparklocal_identity_edit") === "true",
  autoRefineEnabled: localStorage.getItem("sparklocal_auto_refine") === "true",
  faceDetailerEnabled: localStorage.getItem("sparklocal_face_detailer") !== "false",
  codingModeEnabled: localStorage.getItem("sparklocal_coding_mode") === "true",
  gpuName: "",
  imgAbortController: null,
  musicAbortController: null,
  abortController: null,
  appAbortController: null,
  trainAbortController: null,
  editImageBlob: null,
  maskHasStrokes: false,
  maskHistory: [],
  currentPreviewItem: null,
  lastSelectedImgModel: "",
  lastImgMode: "generate",
};

const el = {
  tabChatBtn: document.getElementById("tabChatBtn"),
  tabVoiceBtn: document.getElementById("tabVoiceBtn"),
  tabImageBtn: document.getElementById("tabImageBtn"),
  tabMusicBtn: document.getElementById("tabMusicBtn"),
  tabAppBtn: document.getElementById("tabAppBtn"),
  tabTrainBtn: document.getElementById("tabTrainBtn"),
  tabToolsBtn: document.getElementById("tabToolsBtn"),
  tabSettingsBtn: document.getElementById("tabSettingsBtn"),
  chatSidebarGroup: document.getElementById("chatSidebarGroup"),
  voiceSidebarGroup: document.getElementById("voiceSidebarGroup"),
  imageSidebarGroup: document.getElementById("imageSidebarGroup"),
  musicSidebarGroup: document.getElementById("musicSidebarGroup"),
  appSidebarGroup: document.getElementById("appSidebarGroup"),
  trainSidebarGroup: document.getElementById("trainSidebarGroup"),
  toolsSidebarGroup: document.getElementById("toolsSidebarGroup"),
  settingsSidebarGroup: document.getElementById("settingsSidebarGroup"),
  chatWorkspace: document.getElementById("chatWorkspace"),
  voiceWorkspace: document.getElementById("voiceWorkspace"),
  imageWorkspace: document.getElementById("imageWorkspace"),
  musicWorkspace: document.getElementById("musicWorkspace"),
  appWorkspace: document.getElementById("appWorkspace"),
  trainWorkspace: document.getElementById("trainWorkspace"),
  toolsWorkspace: document.getElementById("toolsWorkspace"),
  settingsWorkspace: document.getElementById("settingsWorkspace"),
  topGpuText: document.getElementById("topGpuText"),
  composerAttachBtn: document.getElementById("composerAttachBtn"),
  settingsIdentityToggleBtn: document.getElementById("settingsIdentityToggleBtn"),
  settingsIdentityToggleText: document.getElementById("settingsIdentityToggleText"),
  goChatFromSettings: document.getElementById("goChatFromSettings"),
  goImageFromSettings: document.getElementById("goImageFromSettings"),
  goMusicFromSettings: document.getElementById("goMusicFromSettings"),
  goAppFromSettings: document.getElementById("goAppFromSettings"),
  goTrainFromSettings: document.getElementById("goTrainFromSettings"),

  modelSelect: document.getElementById("modelSelect"),
  ollamaBadge: document.getElementById("ollamaBadge"),
  gpuBadge: document.getElementById("gpuBadge"),
  ggufPathInput: document.getElementById("ggufPathInput"),
  importModelBtn: document.getElementById("importModelBtn"),
  modelFeedback: document.getElementById("modelFeedback"),
  modeHint: document.getElementById("modeHint"),
  perfStats: document.getElementById("perfStats"),
  newChatBtn: document.getElementById("newChatBtn"),
  clearDocsBtn: document.getElementById("clearDocsBtn"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  browseFilesBtn: document.getElementById("browseFilesBtn"),
  folderPathInput: document.getElementById("folderPathInput"),
  indexFolderBtn: document.getElementById("indexFolderBtn"),
  docFeedback: document.getElementById("docFeedback"),
  docList: document.getElementById("docList"),
  tempRange: document.getElementById("tempRange"),
  tempVal: document.getElementById("tempVal"),
  ctxRange: document.getElementById("ctxRange"),
  ctxVal: document.getElementById("ctxVal"),
  codingModeToggleBtn: document.getElementById("codingModeToggleBtn"),
  codingModeToggleText: document.getElementById("codingModeToggleText"),
  systemPromptInput: document.getElementById("systemPromptInput"),
  chatScroll: document.getElementById("chatScroll"),
  emptyState: document.getElementById("emptyState"),
  messages: document.getElementById("messages"),
  chatForm: document.getElementById("chatForm"),
  promptInput: document.getElementById("promptInput"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),

  imgModelSelect: document.getElementById("imgModelSelect"),
  editModelSelect: document.getElementById("editModelSelect"),
  identityEditToggleBtn: document.getElementById("identityEditToggleBtn"),
  identityEditToggleText: document.getElementById("identityEditToggleText"),
  quickIdentityToggleBtn: document.getElementById("quickIdentityToggleBtn"),
  quickIdentityToggleText: document.getElementById("quickIdentityToggleText"),
  autoRefineToggleBtn: document.getElementById("autoRefineToggleBtn"),
  autoRefineToggleText: document.getElementById("autoRefineToggleText"),
  faceDetailToggleBtn: document.getElementById("faceDetailToggleBtn"),
  faceDetailToggleText: document.getElementById("faceDetailToggleText"),
  imgEngineBadge: document.getElementById("imgEngineBadge"),
  imgGpuBadge: document.getElementById("imgGpuBadge"),
  imgModelPathInput: document.getElementById("imgModelPathInput"),
  importImgModelBtn: document.getElementById("importImgModelBtn"),
  imgModelFeedback: document.getElementById("imgModelFeedback"),
  imgSizeSelect: document.getElementById("imgSizeSelect"),
  imgStepsRange: document.getElementById("imgStepsRange"),
  imgStepsVal: document.getElementById("imgStepsVal"),
  imgCfgRange: document.getElementById("imgCfgRange"),
  imgCfgVal: document.getElementById("imgCfgVal"),
  imgSamplerSelect: document.getElementById("imgSamplerSelect"),
  imgSeedInput: document.getElementById("imgSeedInput"),
  imgNegInput: document.getElementById("imgNegInput"),
  imgForm: document.getElementById("imgForm"),
  imgPromptInput: document.getElementById("imgPromptInput"),
  imgEnhanceStyleSelect: document.getElementById("imgEnhanceStyleSelect"),
  imgEnhanceBtn: document.getElementById("imgEnhanceBtn"),
  imgGenBtn: document.getElementById("imgGenBtn"),
  imgStatusBar: document.getElementById("imgStatusBar"),
  imgPerfStats: document.getElementById("imgPerfStats"),
  imgLivePanel: document.getElementById("imgLivePanel"),
  imgLiveStage: document.getElementById("imgLiveStage"),
  imgLiveDetail: document.getElementById("imgLiveDetail"),
  imgLivePercent: document.getElementById("imgLivePercent"),
  imgCancelBtn: document.getElementById("imgCancelBtn"),
  imgProgressFill: document.getElementById("imgProgressFill"),
  imgLiveViewport: document.getElementById("imgLiveViewport"),
  imgOrbStage: document.getElementById("imgOrbStage"),
  imgOrbCaption: document.getElementById("imgOrbCaption"),
  imgLivePreview: document.getElementById("imgLivePreview"),
  imgLivePreviewBadge: document.getElementById("imgLivePreviewBadge"),
  imgCompleteBanner: document.getElementById("imgCompleteBanner"),
  techPercent: document.getElementById("techPercent"),
  techStage: document.getElementById("techStage"),
  techModel: document.getElementById("techModel"),
  techGpu: document.getElementById("techGpu"),
  techResolution: document.getElementById("techResolution"),
  techSteps: document.getElementById("techSteps"),
  techElapsed: document.getElementById("techElapsed"),
  imgPreviewCard: document.getElementById("imgPreviewCard"),
  imgPreview: document.getElementById("imgPreview"),
  imgPreviewInfo: document.getElementById("imgPreviewInfo"),
  imgDownloadLink: document.getElementById("imgDownloadLink"),
  imgFaceDetailBtn: document.getElementById("imgFaceDetailBtn"),
  imgRefineBtn: document.getElementById("imgRefineBtn"),
  imgFullscreenBtn: document.getElementById("imgFullscreenBtn"),
  imgRegenBtn: document.getElementById("imgRegenBtn"),
  editPreviewBtn: document.getElementById("editPreviewBtn"),
  imgLightboxModal: document.getElementById("imgLightboxModal"),
  imgLightboxImg: document.getElementById("imgLightboxImg"),
  closeLightboxBtn: document.getElementById("closeLightboxBtn"),
  imgGallery: document.getElementById("imgGallery"),
  galleryCount: document.getElementById("galleryCount"),

  imgModeGenBtn: document.getElementById("imgModeGenBtn"),
  imgModeEditBtn: document.getElementById("imgModeEditBtn"),
  imgModeNote: document.getElementById("imgModeNote"),
  imgEditPane: document.getElementById("imgEditPane"),
  editFileInput: document.getElementById("editFileInput"),
  uploadEditBtn: document.getElementById("uploadEditBtn"),
  brushSizeRange: document.getElementById("brushSizeRange"),
  brushSizeVal: document.getElementById("brushSizeVal"),
  editStrengthRange: document.getElementById("editStrengthRange"),
  editStrengthVal: document.getElementById("editStrengthVal"),
  undoMaskBtn: document.getElementById("undoMaskBtn"),
  clearMaskBtn: document.getElementById("clearMaskBtn"),
  editPlaceholder: document.getElementById("editPlaceholder"),
  canvasStage: document.getElementById("canvasStage"),
  editBaseCanvas: document.getElementById("editBaseCanvas"),
  editMaskCanvas: document.getElementById("editMaskCanvas"),

  musicEngineBadge: document.getElementById("musicEngineBadge"),
  musicGpuBadge: document.getElementById("musicGpuBadge"),
  musicDurRange: document.getElementById("musicDurRange"),
  musicDurVal: document.getElementById("musicDurVal"),
  musicStepsRange: document.getElementById("musicStepsRange"),
  musicStepsVal: document.getElementById("musicStepsVal"),
  musicCfgRange: document.getElementById("musicCfgRange"),
  musicCfgVal: document.getElementById("musicCfgVal"),
  musicSeedInput: document.getElementById("musicSeedInput"),
  musicForm: document.getElementById("musicForm"),
  musicPromptInput: document.getElementById("musicPromptInput"),
  musicLyricsInput: document.getElementById("musicLyricsInput"),
  musicGenBtn: document.getElementById("musicGenBtn"),
  musicStatusBar: document.getElementById("musicStatusBar"),
  musicPerfStats: document.getElementById("musicPerfStats"),
  musicLivePanel: document.getElementById("musicLivePanel"),
  musicLiveStage: document.getElementById("musicLiveStage"),
  musicLiveDetail: document.getElementById("musicLiveDetail"),
  musicLivePercent: document.getElementById("musicLivePercent"),
  musicCancelBtn: document.getElementById("musicCancelBtn"),
  musicProgressFill: document.getElementById("musicProgressFill"),
  musicOrbStage: document.getElementById("musicOrbStage"),
  musicOrbCaption: document.getElementById("musicOrbCaption"),
  musicCompleteBanner: document.getElementById("musicCompleteBanner"),
  musicTechPercent: document.getElementById("musicTechPercent"),
  musicTechStage: document.getElementById("musicTechStage"),
  musicTechModel: document.getElementById("musicTechModel"),
  musicTechGpu: document.getElementById("musicTechGpu"),
  musicTechDuration: document.getElementById("musicTechDuration"),
  musicTechSteps: document.getElementById("musicTechSteps"),
  musicTechElapsed: document.getElementById("musicTechElapsed"),
  musicPreviewCard: document.getElementById("musicPreviewCard"),
  musicPreviewTitle: document.getElementById("musicPreviewTitle"),
  musicPreviewInfo: document.getElementById("musicPreviewInfo"),
  musicPlayer: document.getElementById("musicPlayer"),
  musicDownloadLink: document.getElementById("musicDownloadLink"),
  musicGallery: document.getElementById("musicGallery"),
  musicGalleryCount: document.getElementById("musicGalleryCount"),

  voiceEngineBadge: document.getElementById("voiceEngineBadge"),
  voiceGpuBadge: document.getElementById("voiceGpuBadge"),
  voiceModelSelect: document.getElementById("voiceModelSelect"),
  voiceLangSelect: document.getElementById("voiceLangSelect"),
  voicePresetSelect: document.getElementById("voicePresetSelect"),
  voiceEngineModeSelect: document.getElementById("voiceEngineModeSelect"),
  voiceEmotionSelect: document.getElementById("voiceEmotionSelect"),
  voiceExagRange: document.getElementById("voiceExagRange"),
  voiceExagVal: document.getElementById("voiceExagVal"),
  voiceEngageRange: document.getElementById("voiceEngageRange"),
  voiceEngageVal: document.getElementById("voiceEngageVal"),
  voiceVarRange: document.getElementById("voiceVarRange"),
  voiceVarVal: document.getElementById("voiceVarVal"),
  voiceSpeedRange: document.getElementById("voiceSpeedRange"),
  voiceSpeedVal: document.getElementById("voiceSpeedVal"),
  voicePitchRange: document.getElementById("voicePitchRange"),
  voicePitchVal: document.getElementById("voicePitchVal"),
  voicePauseRange: document.getElementById("voicePauseRange"),
  voicePauseVal: document.getElementById("voicePauseVal"),
  voiceSampleInput: document.getElementById("voiceSampleInput"),
  uploadVoiceSampleBtn: document.getElementById("uploadVoiceSampleBtn"),
  recordVoiceSampleBtn: document.getElementById("recordVoiceSampleBtn"),
  voiceSampleFeedback: document.getElementById("voiceSampleFeedback"),
  voiceSamplesList: document.getElementById("voiceSamplesList"),
  voiceStatusHint: document.getElementById("voiceStatusHint"),
  voicePerfStats: document.getElementById("voicePerfStats"),
  voiceAutoLoopBtn: document.getElementById("voiceAutoLoopBtn"),
  voiceAutoLoopText: document.getElementById("voiceAutoLoopText"),
  voiceStageCard: document.getElementById("voiceStageCard"),
  voiceOrbBtn: document.getElementById("voiceOrbBtn"),
  voiceOrbCore: document.getElementById("voiceOrbCore"),
  voiceLiveEq: document.getElementById("voiceLiveEq"),
  voiceStateLabel: document.getElementById("voiceStateLabel"),
  voiceLiveSubtitle: document.getElementById("voiceLiveSubtitle"),
  voiceTalkBtn: document.getElementById("voiceTalkBtn"),
  voiceInterruptBtn: document.getElementById("voiceInterruptBtn"),
  voiceTestBtn: document.getElementById("voiceTestBtn"),
  voiceClearBtn: document.getElementById("voiceClearBtn"),
  voicePersonaInput: document.getElementById("voicePersonaInput"),
  voiceTurnCount: document.getElementById("voiceTurnCount"),
  voiceTranscript: document.getElementById("voiceTranscript"),
  voiceAudioPlayer: document.getElementById("voiceAudioPlayer"),
  voiceTextForm: document.getElementById("voiceTextForm"),
  voiceTextInput: document.getElementById("voiceTextInput"),
  voiceTextSendBtn: document.getElementById("voiceTextSendBtn"),

  appEngineBadge: document.getElementById("appEngineBadge"),
  appAdbBadge: document.getElementById("appAdbBadge"),
  appModelSelect: document.getElementById("appModelSelect"),
  appModeSelect: document.getElementById("appModeSelect"),
  appNameInput: document.getElementById("appNameInput"),
  appPackageInput: document.getElementById("appPackageInput"),
  appVersionInput: document.getElementById("appVersionInput"),
  appAccentInput: document.getElementById("appAccentInput"),
  appInternetCheck: document.getElementById("appInternetCheck"),
  appPerfStats: document.getElementById("appPerfStats"),
  appForm: document.getElementById("appForm"),
  appPromptInput: document.getElementById("appPromptInput"),
  appRefineToggleBtn: document.getElementById("appRefineToggleBtn"),
  appRefineToggleText: document.getElementById("appRefineToggleText"),
  appBuildBtn: document.getElementById("appBuildBtn"),
  appStatusBar: document.getElementById("appStatusBar"),
  appLivePanel: document.getElementById("appLivePanel"),
  appLiveStage: document.getElementById("appLiveStage"),
  appLiveDetail: document.getElementById("appLiveDetail"),
  appLivePercent: document.getElementById("appLivePercent"),
  appCancelBtn: document.getElementById("appCancelBtn"),
  appProgressFill: document.getElementById("appProgressFill"),
  appLiveTokens: document.getElementById("appLiveTokens"),
  appLiveLog: document.getElementById("appLiveLog"),
  appTechPercent: document.getElementById("appTechPercent"),
  appTechStage: document.getElementById("appTechStage"),
  appTechModel: document.getElementById("appTechModel"),
  appTechPkg: document.getElementById("appTechPkg"),
  appTechToolchain: document.getElementById("appTechToolchain"),
  appTechElapsed: document.getElementById("appTechElapsed"),
  appResultCard: document.getElementById("appResultCard"),
  appRefreshPreviewBtn: document.getElementById("appRefreshPreviewBtn"),
  appPhoneFrame: document.getElementById("appPhoneFrame"),
  appNativePreviewNote: document.getElementById("appNativePreviewNote"),
  appResultTitle: document.getElementById("appResultTitle"),
  appResultMeta: document.getElementById("appResultMeta"),
  appDownloadApkLink: document.getElementById("appDownloadApkLink"),
  appDownloadZipLink: document.getElementById("appDownloadZipLink"),
  appAdbInstallBtn: document.getElementById("appAdbInstallBtn"),
  appEditorLabel: document.getElementById("appEditorLabel"),
  appCopyCodeBtn: document.getElementById("appCopyCodeBtn"),
  appRecompileBtn: document.getElementById("appRecompileBtn"),
  appCodeEditor: document.getElementById("appCodeEditor"),
  appGallery: document.getElementById("appGallery"),
  appGalleryCount: document.getElementById("appGalleryCount"),

  trainEngineBadge: document.getElementById("trainEngineBadge"),
  trainGpuBadge: document.getElementById("trainGpuBadge"),
  trainApplyToggleBtn: document.getElementById("trainApplyToggleBtn"),
  trainApplyToggleText: document.getElementById("trainApplyToggleText"),
  trainActiveLoraSelect: document.getElementById("trainActiveLoraSelect"),
  trainLoraScaleRange: document.getElementById("trainLoraScaleRange"),
  trainLoraScaleVal: document.getElementById("trainLoraScaleVal"),
  trainAlgoSelect: document.getElementById("trainAlgoSelect"),
  trainBaseSelect: document.getElementById("trainBaseSelect"),
  trainDownloadBaseBtn: document.getElementById("trainDownloadBaseBtn"),
  trainBaseDownloadInfo: document.getElementById("trainBaseDownloadInfo"),
  trainPresetSelect: document.getElementById("trainPresetSelect"),
  trainRunNameInput: document.getElementById("trainRunNameInput"),
  trainEpochsInput: document.getElementById("trainEpochsInput"),
  trainRankSelect: document.getElementById("trainRankSelect"),
  trainLrSelect: document.getElementById("trainLrSelect"),
  trainSeqSelect: document.getElementById("trainSeqSelect"),
  trainPerfStats: document.getElementById("trainPerfStats"),
  trainRulesCount: document.getElementById("trainRulesCount"),
  trainRuleTitleInput: document.getElementById("trainRuleTitleInput"),
  trainRuleBodyInput: document.getElementById("trainRuleBodyInput"),
  trainAddRuleBtn: document.getElementById("trainAddRuleBtn"),
  trainRulesList: document.getElementById("trainRulesList"),
  trainJsonlInput: document.getElementById("trainJsonlInput"),
  trainImportJsonlBtn: document.getElementById("trainImportJsonlBtn"),
  trainSftPane: document.getElementById("trainSftPane"),
  trainDpoPane: document.getElementById("trainDpoPane"),
  trainSynthPane: document.getElementById("trainSynthPane"),
  trainSftPromptInput: document.getElementById("trainSftPromptInput"),
  trainSftResponseInput: document.getElementById("trainSftResponseInput"),
  trainSftCatInput: document.getElementById("trainSftCatInput"),
  trainAddSftBtn: document.getElementById("trainAddSftBtn"),
  trainDpoPromptInput: document.getElementById("trainDpoPromptInput"),
  trainDpoRejectedInput: document.getElementById("trainDpoRejectedInput"),
  trainDpoChosenInput: document.getElementById("trainDpoChosenInput"),
  trainAddDpoBtn: document.getElementById("trainAddDpoBtn"),
  trainSynthTopicInput: document.getElementById("trainSynthTopicInput"),
  trainSynthStyleInput: document.getElementById("trainSynthStyleInput"),
  trainSynthCountInput: document.getElementById("trainSynthCountInput"),
  trainSynthModelSelect: document.getElementById("trainSynthModelSelect"),
  trainSynthBtn: document.getElementById("trainSynthBtn"),
  trainFeedback: document.getElementById("trainFeedback"),
  trainDatasetCount: document.getElementById("trainDatasetCount"),
  trainDatasetList: document.getElementById("trainDatasetList"),
  trainStartLoraBtn: document.getElementById("trainStartLoraBtn"),
  trainCancelBtn: document.getElementById("trainCancelBtn"),
  trainLivePanel: document.getElementById("trainLivePanel"),
  trainLiveStage: document.getElementById("trainLiveStage"),
  trainLiveDetail: document.getElementById("trainLiveDetail"),
  trainLivePercent: document.getElementById("trainLivePercent"),
  trainProgressFill: document.getElementById("trainProgressFill"),
  trainChartLossLabel: document.getElementById("trainChartLossLabel"),
  trainLossSvg: document.getElementById("trainLossSvg"),
  trainTechEpoch: document.getElementById("trainTechEpoch"),
  trainTechStep: document.getElementById("trainTechStep"),
  trainTechLoss: document.getElementById("trainTechLoss"),
  trainTechTps: document.getElementById("trainTechTps"),
  trainTechVram: document.getElementById("trainTechVram"),
  trainTechEta: document.getElementById("trainTechEta"),
  trainAdaptersCount: document.getElementById("trainAdaptersCount"),
  trainAdaptersList: document.getElementById("trainAdaptersList"),
  trainEvalPromptInput: document.getElementById("trainEvalPromptInput"),
  trainEvalModelSelect: document.getElementById("trainEvalModelSelect"),
  trainEvalBtn: document.getElementById("trainEvalBtn"),
  trainEvalGrid: document.getElementById("trainEvalGrid"),
  trainEvalBaseOut: document.getElementById("trainEvalBaseOut"),
  trainEvalTrainedOut: document.getElementById("trainEvalTrainedOut"),
};

const MODE_HINTS = {
  auto: "Auto: Answers prompts & checks local docs",
  rag: "Docs Q&A: Answers strictly from your indexed files",
  chat: "General AI: Direct offline model chat",
};

function switchWorkspace(target) {
  state.workspace = target;
  if (target !== "voice" && state.voiceState !== "idle") {
    stopVoiceSession();
  }
  const views = [
    ["chat", el.tabChatBtn, el.chatSidebarGroup, el.chatWorkspace],
    ["voice", el.tabVoiceBtn, el.voiceSidebarGroup, el.voiceWorkspace],
    ["image", el.tabImageBtn, el.imageSidebarGroup, el.imageWorkspace],
    ["music", el.tabMusicBtn, el.musicSidebarGroup, el.musicWorkspace],
    ["app", el.tabAppBtn, el.appSidebarGroup, el.appWorkspace],
    ["train", el.tabTrainBtn, el.trainSidebarGroup, el.trainWorkspace],
    ["tools", el.tabToolsBtn, el.toolsSidebarGroup, el.toolsWorkspace],
    ["settings", el.tabSettingsBtn, el.settingsSidebarGroup, el.settingsWorkspace],
  ];
  for (const [name, btn, side, main] of views) {
    const active = target === name;
    btn?.classList.toggle("active", active);
    side?.classList.toggle("hidden", !active);
    main?.classList.toggle("hidden", !active);
  }
  refreshStatus();
  if (target === "image") {
    prewarmPromptEnhancer();
  } else if (target === "voice") {
    prewarmVoiceMode();
  } else if (target === "train") {
    refreshTrainState();
  }
}

let _lastVoicePrewarmMs = 0;
function prewarmVoiceMode() {
  if (state.generatingImage || state.generatingMusic || state.voiceSessionActive) return;
  const now = Date.now();
  if (now - _lastVoicePrewarmMs < 10000) return;
  _lastVoicePrewarmMs = now;
  fetch("/api/voice/prewarm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: el.voiceModelSelect?.value || el.modelSelect?.value || "" }),
  }).catch(() => {});
}

let _lastEnhancerPrewarmMs = 0;
function prewarmPromptEnhancer() {
  if (state.generatingImage || state.generatingMusic || state.voiceSessionActive) return;
  const now = Date.now();
  if (now - _lastEnhancerPrewarmMs < 8000) return;
  _lastEnhancerPrewarmMs = now;
  fetch("/api/image/prewarm-enhancer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: el.modelSelect?.value || "" }),
  }).catch(() => {});
}

function setDisconnectedBadges() {
  for (const badge of [el.ollamaBadge, el.imgEngineBadge, el.musicEngineBadge, el.voiceEngineBadge]) {
    if (!badge) continue;
    badge.className = "badge badge-warn";
    badge.textContent = "Server disconnected";
  }
}

function formatRequestError(err) {
  const msg = err?.message || String(err || "Unknown error");
  if (err?.name === "TypeError" || /failed to fetch|networkerror|load failed/i.test(msg)) {
    setDisconnectedBadges();
    return "SparkLocal backend server is disconnected (Failed to fetch). Please launch SparkLocal from your Desktop or Start Menu shortcut.";
  }
  return msg;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderMarkdown(raw) {
  if (!raw) return "";
  const blocks = [];
  const makeBlockHtml = (lang, code) => {
    const idx = blocks.length;
    const safeLang = escapeHtml((lang || "code").trim() || "code");
    const safeCode = escapeHtml(code.replace(/\n$/, ""));
    blocks.push(
      `<div class="code-wrap"><div class="code-head"><span>${safeLang}</span><button type="button" class="copy-btn" data-copy-idx="${idx}">Copy</button></div><pre><code>${safeCode}</code></pre></div>`
    );
    return `\n@@CODE_BLOCK_${idx}@@\n`;
  };

  // Handle closed code fences as well as in-progress/unclosed trailing fences cleanly.
  let text = raw.replace(/```([^\n`]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => makeBlockHtml(lang, code));
  text = text.replace(/```([^\n`]*)\r?\n([\s\S]*)$/g, (_, lang, code) => makeBlockHtml(lang, code));

  text = escapeHtml(text);
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  text = text.replace(/^#{4,6} (.+)$/gm, "<h4>$1</h4>");
  text = text.replace(/^### (.+)$/gm, "<h4>$1</h4>");
  text = text.replace(/^## (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^# (.+)$/gm, "<h2>$1</h2>");

  const lines = text.split("\n");
  const out = [];
  let inList = false;

  for (const line of lines) {
    const trimmed = line.trim();
    const bullet = line.match(/^\s*[-*] (.+)/);
    if (bullet && !trimmed.startsWith("@@CODE_BLOCK_")) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${bullet[1]}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (/^@@CODE_BLOCK_\d+@@$/.test(trimmed)) {
        out.push(trimmed);
      } else if (trimmed === "") {
        out.push("");
      } else if (/^<h[234]>/.test(line)) {
        out.push(line);
      } else {
        out.push(`<p>${line}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");

  let html = out.join("\n");
  blocks.forEach((blockHtml, idx) => {
    // Use function replacement so '$' sequences in generated code ($1, $&, $$) never get mangled.
    html = html.replace(`@@CODE_BLOCK_${idx}@@`, () => blockHtml);
  });
  if (blocks.length > 1) {
    html += `<div style="margin-top:8px"><button type="button" class="btn btn-secondary copy-all-code-btn" style="font-size:12px;padding:6px 12px">📋 Copy All ${blocks.length} Code Blocks Combined</button></div>`;
  }
  return html;
}

function attachCopyHandlers(container) {
  container.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-wrap")?.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy"), 1400);
      } catch {
        btn.textContent = "Failed";
      }
    });
  });
  container.querySelectorAll(".copy-all-code-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pres = Array.from(container.querySelectorAll(".code-wrap pre"));
      if (!pres.length) return;
      try {
        await navigator.clipboard.writeText(pres.map((p) => p.innerText).join("\n\n"));
        const orig = btn.textContent;
        btn.textContent = "All Copied!";
        setTimeout(() => (btn.textContent = orig), 1500);
      } catch {
        btn.textContent = "Copy failed";
      }
    });
  });
}

function showDocFeedback(msg, isError = false) {
  el.docFeedback.textContent = msg;
  el.docFeedback.classList.toggle("error", isError);
  el.docFeedback.classList.remove("hidden");
}

function renderDocuments(docs) {
  el.docList.innerHTML = "";
  if (!docs.length) {
    el.docList.innerHTML = `<li class="hint">No local files indexed yet.</li>`;
    return;
  }
  for (const doc of docs) {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.innerHTML = `
      <div class="doc-meta" title="${escapeHtml(doc.source_path)}">
        <span class="doc-name">${escapeHtml(doc.filename)}</span>
        <span class="doc-sub">${doc.chunk_count} chunks${doc.embed_model ? " · vector" : " · keyword"}</span>
      </div>
      <button class="doc-del" title="Remove document" data-id="${doc.id}">✕</button>
    `;
    li.querySelector(".doc-del").addEventListener("click", () => deleteDoc(doc.id));
    el.docList.appendChild(li);
  }
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    if (data.engine_ready && data.models.length) {
      el.ollamaBadge.className = "badge badge-ok";
      const engineLabel = data.bundled_engine ? "Offline GPU Engine Ready" : "Ollama Ready";
      el.ollamaBadge.textContent = `${engineLabel} (${data.models.length} model${data.models.length === 1 ? "" : "s"})`;
    } else if (data.engine_ready) {
      el.ollamaBadge.className = "badge badge-warn";
      el.ollamaBadge.textContent = "Engine Ready — Import a .gguf model";
    } else {
      el.ollamaBadge.className = "badge badge-warn";
      el.ollamaBadge.textContent = "Local Engine Missing";
    }

    state.gpuName = data.gpu || "CPU / Integrated Mode";
    const gpuText = data.gpu ? `GPU: ${data.gpu}` : "CPU / Integrated Mode";
    if (el.topGpuText) el.topGpuText.textContent = gpuText;
    const gpuClass = data.gpu ? "badge badge-ok" : "badge badge-neutral";
    el.gpuBadge.className = gpuClass;
    el.gpuBadge.textContent = gpuText;
    el.imgGpuBadge.className = gpuClass;
    el.imgGpuBadge.textContent = gpuText;
    el.musicGpuBadge.className = gpuClass;
    el.musicGpuBadge.textContent = gpuText;
    if (el.voiceGpuBadge) {
      el.voiceGpuBadge.className = gpuClass;
      el.voiceGpuBadge.textContent = gpuText;
    }
    if (el.trainGpuBadge) {
      el.trainGpuBadge.className = gpuClass;
      el.trainGpuBadge.textContent = gpuText;
    }
    if (el.trainEngineBadge) {
      el.trainEngineBadge.className = data.train_ready ? "badge badge-ok" : "badge badge-warn";
      el.trainEngineBadge.textContent = data.train_ready ? "PyTorch CUDA LoRA Ready" : "Training Runtime Missing";
    }

    if (el.voiceEngineBadge) {
      const vs = data.voice_status || {};
      if (data.voice_ready) {
        el.voiceEngineBadge.className = "badge badge-ok";
        el.voiceEngineBadge.textContent = vs.chatterbox_ready
          ? "Whisper + Kokoro + Chatterbox Ready"
          : "Whisper + Kokoro Voice Ready";
      } else {
        el.voiceEngineBadge.className = "badge badge-warn";
        el.voiceEngineBadge.textContent = "Voice Models Loading / Missing";
      }
    }

    if (data.music_ready) {
      el.musicEngineBadge.className = "badge badge-ok";
      el.musicEngineBadge.textContent = "ACE-Step 3.5B Ready (Offline)";
    } else {
      el.musicEngineBadge.className = "badge badge-warn";
      el.musicEngineBadge.textContent = "ACE-Step Runtime/Model Missing";
    }

    if (el.appEngineBadge) {
      const ab = data.app_builder || {};
      if (ab.ready) {
        el.appEngineBadge.className = "badge badge-ok";
        el.appEngineBadge.textContent = `${ab.platform || "Android SDK"} · ${ab.jdk_name || "JDK"} Ready`;
      } else {
        el.appEngineBadge.className = "badge badge-warn";
        el.appEngineBadge.textContent = "JDK / Android SDK Missing";
      }
      const devs = ab.adb_devices || [];
      state.adbConnected = devs.length > 0;
      if (el.appAdbBadge) {
        el.appAdbBadge.className = state.adbConnected ? "badge badge-ok" : "badge badge-neutral";
        el.appAdbBadge.textContent = state.adbConnected
          ? `ADB: ${devs[0].model || devs[0].serial}`
          : "ADB: No USB Phone Connected";
      }
      if (el.appAdbInstallBtn) {
        el.appAdbInstallBtn.classList.toggle("hidden", !state.adbConnected || !state.currentAppMeta);
      }
    }

    const prev = el.modelSelect.value;
    el.modelSelect.innerHTML = "";
    if (data.models.length) {
      for (const m of data.models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} (${m.size_gb} GB)`;
        el.modelSelect.appendChild(opt);
      }
      if (prev && data.models.some((m) => m.id === prev)) {
        el.modelSelect.value = prev;
      }
    } else {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No .gguf model loaded";
      el.modelSelect.appendChild(opt);
    }

    if (el.voiceModelSelect) {
      const prevVoice = el.voiceModelSelect.value;
      el.voiceModelSelect.innerHTML = "";
      if (data.models.length) {
        for (const m of data.models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.name} (${m.size_gb} GB)`;
          el.voiceModelSelect.appendChild(opt);
        }
        if (prevVoice && data.models.some((m) => m.id === prevVoice)) {
          el.voiceModelSelect.value = prevVoice;
        }
        if (state.workspace === "voice" && _lastVoicePrewarmMs === 0) {
          prewarmVoiceMode();
        }
      } else {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No .gguf model loaded";
        el.voiceModelSelect.appendChild(opt);
      }
    }

    if (el.appModelSelect) {
      const prevAppModel = el.appModelSelect.value;
      el.appModelSelect.innerHTML = "";
      if (data.models.length) {
        for (const m of data.models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.name} (${m.size_gb} GB)`;
          el.appModelSelect.appendChild(opt);
        }
        if (prevAppModel && data.models.some((m) => m.id === prevAppModel)) {
          el.appModelSelect.value = prevAppModel;
        } else {
          const best = data.models.find((m) => m.id.toLowerCase().includes("7b") || m.id.toLowerCase().includes("coder"));
          if (best) el.appModelSelect.value = best.id;
        }
      } else {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No .gguf model loaded";
        el.appModelSelect.appendChild(opt);
      }
    }

    for (const sel of [el.trainSynthModelSelect, el.trainEvalModelSelect]) {
      if (!sel) continue;
      const prevSel = sel.value;
      sel.innerHTML = "";
      if (data.models.length) {
        for (const m of data.models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.name} (${m.size_gb} GB)`;
          sel.appendChild(opt);
        }
        if (prevSel && data.models.some((m) => m.id === prevSel)) sel.value = prevSel;
      }
    }

    // Image models & engine
    const imgModels = data.image_models || [];
    const editModels = data.edit_models || [];
    if (data.image_engine_ready && (imgModels.length || editModels.length)) {
      el.imgEngineBadge.className = "badge badge-ok";
      el.imgEngineBadge.textContent = data.kontext_ready
        ? "SDXL + FLUX.1-Kontext Ready"
        : `SDXL Vulkan Ready (${imgModels.length} model${imgModels.length === 1 ? "" : "s"})`;
    } else if (data.image_engine_ready) {
      el.imgEngineBadge.className = "badge badge-warn";
      el.imgEngineBadge.textContent = "Engine Ready — Import .safetensors/.gguf";
    } else {
      el.imgEngineBadge.className = "badge badge-warn";
      el.imgEngineBadge.textContent = "Image Engine Missing";
    }

    const prevImg = el.imgModelSelect.value;
    el.imgModelSelect.innerHTML = "";
    if (imgModels.length) {
      for (const m of imgModels) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} (${m.size_gb} GB)`;
        el.imgModelSelect.appendChild(opt);
      }
      if (prevImg && imgModels.some((m) => m.id === prevImg)) {
        el.imgModelSelect.value = prevImg;
      }
      if (el.imgModelSelect.value && el.imgModelSelect.value !== state.lastSelectedImgModel) {
        state.lastSelectedImgModel = el.imgModelSelect.value;
        applyImgModelPreset();
      }
    } else {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No image model loaded";
      el.imgModelSelect.appendChild(opt);
    }

    const prevEdit = el.editModelSelect.value;
    el.editModelSelect.innerHTML = "";
    if (editModels.length) {
      for (const m of editModels) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} (${m.size_gb} GB)`;
        if (m.kind === "kontext") {
          opt.dataset.kind = "kontext";
        }
        el.editModelSelect.appendChild(opt);
      }
      if (prevEdit && editModels.some((m) => m.id === prevEdit)) {
        el.editModelSelect.value = prevEdit;
      }
    } else {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No edit model loaded";
      el.editModelSelect.appendChild(opt);
    }
    syncIdentityEditUI();
  } catch {
    setDisconnectedBadges();
  }
}

async function refreshDocuments() {
  const res = await fetch("/api/documents");
  const data = await res.json();
  renderDocuments(data.documents || []);
}

async function refreshGallery() {
  try {
    const res = await fetch("/api/image/gallery");
    const data = await res.json();
    renderGallery(data.images || []);
  } catch {}
}

async function refreshMusicGallery() {
  try {
    const res = await fetch("/api/music/gallery");
    const data = await res.json();
    renderMusicGallery(data.tracks || []);
  } catch {}
}

function showPreviewTrack(track) {
  el.musicPreviewCard.classList.remove("hidden");
  el.musicPreviewTitle.textContent = track.prompt || track.filename;
  const tInfo = track.elapsed_sec ? ` · Generated in ${track.elapsed_sec}s` : "";
  el.musicPreviewInfo.textContent = `${track.duration}s · ${track.steps} steps${tInfo}`;
  el.musicPlayer.src = `${track.url}?t=${Date.now()}`;
  el.musicDownloadLink.href = track.url;
  el.musicDownloadLink.download = track.filename;
}

function renderMusicGallery(tracks) {
  el.musicGalleryCount.textContent = `${tracks.length} track${tracks.length === 1 ? "" : "s"}`;
  el.musicGallery.innerHTML = "";
  if (!tracks.length) {
    el.musicGallery.innerHTML = `<p class="hint">No offline songs generated yet.</p>`;
    return;
  }
  for (const track of tracks) {
    const card = document.createElement("div");
    card.className = "music-track-card";
    card.innerHTML = `
      <div class="music-track-head">
        <div>
          <div style="font-weight:600">${escapeHtml(track.prompt || track.filename)}</div>
          <div class="doc-sub">${track.duration}s · ${track.steps} steps${track.elapsed_sec ? ` · ${track.elapsed_sec}s` : ""}</div>
        </div>
        <div style="display:flex;gap:10px">
          <button type="button" class="link-btn reuse-song-btn">Reuse</button>
          <a class="link-btn" href="${track.url}" download="${escapeHtml(track.filename)}">Save WAV</a>
          <button type="button" class="link-btn del-song-btn" style="color:var(--danger)">Delete</button>
        </div>
      </div>
      <audio controls preload="none" src="${track.url}" style="width:100%"></audio>
    `;
    card.querySelector(".reuse-song-btn").addEventListener("click", () => {
      el.musicPromptInput.value = track.prompt || "";
      el.musicLyricsInput.value = track.lyrics || "";
    });
    card.querySelector(".del-song-btn").addEventListener("click", async () => {
      const res = await fetch(`/api/music/file/${encodeURIComponent(track.filename)}`, { method: "DELETE" });
      const data = await res.json();
      renderMusicGallery(data.tracks || []);
    });
    el.musicGallery.appendChild(card);
  }
}

function updateLiveMusicUI(ev) {
  const pct = Math.max(0, Math.min(100, Number(ev.percent ?? 0)));
  const stage = ev.stage || "Composing Audio...";
  el.musicLiveStage.textContent = stage;
  el.musicLiveDetail.textContent = ev.detail || "";
  el.musicLivePercent.textContent = `${pct}%`;
  el.musicProgressFill.style.width = `${pct}%`;

  el.musicTechPercent.textContent = `${pct}%`;
  el.musicTechStage.textContent = stage.replace(/\.+$/, "");
  if (ev.model) el.musicTechModel.textContent = ev.model;
  if (ev.gpu) el.musicTechGpu.textContent = ev.gpu;
  if (ev.duration) el.musicTechDuration.textContent = ev.duration;
  if (ev.total_steps) {
    const curStep = typeof ev.step === "number" ? ev.step : 0;
    el.musicTechSteps.textContent = curStep > 0 ? `${curStep} / ${ev.total_steps}` : `— / ${ev.total_steps}`;
  }
  if (typeof ev.elapsed_sec === "number") {
    el.musicTechElapsed.textContent = `${ev.elapsed_sec.toFixed(1)}s`;
  }
}

async function generateOfflineMusic(e) {
  e.preventDefault();
  if (state.generatingMusic) return;
  const prompt = el.musicPromptInput.value.trim();
  if (!prompt) return;

  const dur = parseInt(el.musicDurRange.value, 10);
  const steps = parseInt(el.musicStepsRange.value, 10);

  state.generatingMusic = true;
  state.musicAbortController = new AbortController();
  el.musicGenBtn.disabled = true;
  el.musicStatusBar.classList.add("hidden");
  el.musicStatusBar.classList.remove("error");
  el.musicPerfStats.textContent = "Generating song offline…";

  el.musicPreviewCard.classList.add("hidden");
  el.musicLivePanel.classList.remove("hidden", "is-complete", "is-error");
  el.musicOrbStage.classList.remove("hidden");
  el.musicCompleteBanner.classList.add("hidden");
  el.musicCancelBtn.disabled = false;
  el.musicCancelBtn.classList.remove("hidden");
  el.musicOrbCaption.textContent = `Composing ${dur}s song with vocals, lyrics & instruments on RTX GPU…`;

  updateLiveMusicUI({
    percent: 0,
    stage: "Initializing Music Engine...",
    detail: "Connecting to ACE-Step 3.5B offline audio runtime...",
    step: 0,
    total_steps: steps,
    model: "ACE-Step-v1-3.5B (INT4)",
    gpu: state.gpuName || "Detecting GPU...",
    duration: `${dur}s`,
    elapsed_sec: 0.0,
  });

  try {
    const res = await fetch("/api/music/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.musicAbortController.signal,
      body: JSON.stringify({
        prompt,
        lyrics: el.musicLyricsInput.value,
        duration: dur,
        steps,
        guidance_scale: parseFloat(el.musicCfgRange.value),
        seed: parseInt(el.musicSeedInput.value, 10),
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.type === "progress") {
          updateLiveMusicUI(evt);
        } else if (evt.type === "status") {
          updateLiveMusicUI({ stage: evt.message, detail: evt.message });
        } else if (evt.type === "done") {
          updateLiveMusicUI({
            percent: 100,
            stage: "Song Generation Complete",
            detail: `Finished ${evt.track.duration}s audio in ${evt.track.elapsed_sec}s`,
            step: evt.track.steps,
            total_steps: evt.track.steps,
            model: "ACE-Step-v1-3.5B (INT4)",
            gpu: evt.track.gpu || state.gpuName,
            duration: `${evt.track.duration}s`,
            elapsed_sec: evt.track.elapsed_sec,
          });
          el.musicLivePanel.classList.add("is-complete");
          el.musicCancelBtn.classList.add("hidden");
          el.musicCompleteBanner.classList.remove("hidden");
          el.musicPerfStats.textContent = `Generated in ${evt.track.elapsed_sec}s`;
          showPreviewTrack(evt.track);
          renderMusicGallery(evt.tracks || []);
          setTimeout(() => {
            if (!state.generatingMusic) {
              el.musicLivePanel.classList.add("hidden");
            }
          }, 1600);
        } else if (evt.type === "error") {
          el.musicLivePanel.classList.add("is-error");
          el.musicOrbStage.classList.add("hidden");
          el.musicCancelBtn.classList.add("hidden");
          el.musicLiveStage.textContent = "Song Generation Failed";
          el.musicLiveDetail.textContent = evt.error;
          el.musicStatusBar.classList.remove("hidden");
          el.musicStatusBar.textContent = `Error: ${evt.error}`;
          el.musicStatusBar.classList.add("error");
          el.musicPerfStats.textContent = "Failed";
        }
      }
    }
  } catch (err) {
    el.musicOrbStage.classList.add("hidden");
    el.musicCancelBtn.classList.add("hidden");
    if (err.name === "AbortError") {
      el.musicLivePanel.classList.add("is-error");
      el.musicLiveStage.textContent = "Music Generation Cancelled";
      el.musicLiveDetail.textContent = "Stopped by user and freed GPU VRAM.";
      el.musicPerfStats.textContent = "Cancelled";
    } else {
      const msg = formatRequestError(err);
      el.musicLivePanel.classList.add("is-error");
      el.musicLiveStage.textContent = "Connection / Engine Error";
      el.musicLiveDetail.textContent = msg;
      el.musicStatusBar.classList.remove("hidden");
      el.musicStatusBar.textContent = `Error: ${msg}`;
      el.musicStatusBar.classList.add("error");
      el.musicPerfStats.textContent = "";
    }
  } finally {
    state.generatingMusic = false;
    state.musicAbortController = null;
    el.musicGenBtn.disabled = false;
  }
}

function showPreviewImage(item) {
  state.currentPreviewItem = item;
  el.imgPreviewCard.classList.remove("hidden");
  el.imgPreview.src = `${item.url}?t=${Date.now()}`;
  el.imgDownloadLink.href = item.url;
  el.imgDownloadLink.download = item.filename;
  const timeInfo = item.elapsed_sec ? ` · ${item.elapsed_sec}s` : "";
  el.imgPreviewInfo.textContent = `${item.width}×${item.height} · ${item.steps} steps · ${item.model}${timeInfo}`;
}

function applyImgModelPreset() {
  if (!el.imgModelSelect || state.imgMode === "edit") return;
  const name = (el.imgModelSelect.value || "").toLowerCase();
  if (!name) return;
  if (name.includes("flux")) {
    el.imgStepsRange.value = "20";
    el.imgCfgRange.value = "3.5";
    if (el.imgSamplerSelect) el.imgSamplerSelect.value = "euler";
  } else if (name.includes("lightning") || name.includes("turbo") || name.includes("lcm")) {
    el.imgStepsRange.value = "6";
    el.imgCfgRange.value = "1.5";
    if (el.imgSamplerSelect) el.imgSamplerSelect.value = "dpm++2m";
  } else {
    el.imgStepsRange.value = "22";
    el.imgCfgRange.value = "4.5";
    if (el.imgSamplerSelect) el.imgSamplerSelect.value = "dpm++2m_sde";
  }
  el.imgStepsVal.textContent = el.imgStepsRange.value;
  el.imgCfgVal.textContent = el.imgCfgRange.value;
}

function setImgMode(mode) {
  const modeChanged = state.lastImgMode !== mode;
  state.imgMode = mode;
  state.lastImgMode = mode;
  const isEdit = mode === "edit";
  el.imgModeGenBtn.classList.toggle("active", !isEdit);
  el.imgModeEditBtn.classList.toggle("active", isEdit);
  el.imgEditPane.classList.toggle("hidden", !isEdit);
  el.imgGenBtn.textContent = isEdit ? "Apply Offline Edit" : "Generate Image";
  const usingKontext = isEdit && state.identityEditEnabled && (el.editModelSelect.value || "").startsWith("kontext::");
  if (usingKontext) {
    if (parseInt(el.imgStepsRange.value, 10) < 10) {
      el.imgStepsRange.value = "12";
      el.imgStepsVal.textContent = "12";
    }
    if (parseFloat(el.imgCfgRange.value) < 2.2) {
      el.imgCfgRange.value = "2.5";
      el.imgCfgVal.textContent = "2.5";
    }
  } else if (modeChanged) {
    if (isEdit) {
      el.imgStepsRange.value = "8";
      el.imgStepsVal.textContent = "8";
      el.imgCfgRange.value = "2.0";
      el.imgCfgVal.textContent = "2.0";
    } else {
      applyImgModelPreset();
    }
  }
  el.imgModeNote.textContent = isEdit
    ? (usingKontext
        ? "FLUX.1-Kontext preserves faces & structure automatically (mask optional)"
        : "Paint a mask to edit a region, or leave blank for full-image edit")
    : "Full HD 1920×1080 via 1280×704 SDXL + 4x-UltraSharp";
}

function loadSourceIntoEditor(blob, fallbackPrompt = "") {
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    state.editImageBlob = blob;
    el.editBaseCanvas.width = img.naturalWidth;
    el.editBaseCanvas.height = img.naturalHeight;
    el.editMaskCanvas.width = img.naturalWidth;
    el.editMaskCanvas.height = img.naturalHeight;
    const bctx = el.editBaseCanvas.getContext("2d");
    bctx.clearRect(0, 0, img.naturalWidth, img.naturalHeight);
    bctx.drawImage(img, 0, 0);
    clearEditorMask();
    el.editPlaceholder.classList.add("hidden");
    el.canvasStage.classList.remove("hidden");
    setImgMode("edit");
    if (fallbackPrompt && !el.imgPromptInput.value.trim()) {
      el.imgPromptInput.value = fallbackPrompt;
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

function clearEditorMask() {
  const mctx = el.editMaskCanvas.getContext("2d");
  mctx.clearRect(0, 0, el.editMaskCanvas.width, el.editMaskCanvas.height);
  state.maskHasStrokes = false;
  state.maskHistory = [];
}

function exportMaskPngBlob() {
  return new Promise((resolve) => {
    const w = el.editMaskCanvas.width;
    const h = el.editMaskCanvas.height;
    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const octx = out.getContext("2d");
    octx.fillStyle = "#000000";
    octx.fillRect(0, 0, w, h);

    const src = el.editMaskCanvas.getContext("2d").getImageData(0, 0, w, h);
    const dst = octx.getImageData(0, 0, w, h);
    for (let i = 0; i < src.data.length; i += 4) {
      if (src.data[i + 3] > 20) {
        dst.data[i] = 255;
        dst.data[i + 1] = 255;
        dst.data[i + 2] = 255;
        dst.data[i + 3] = 255;
      }
    }
    octx.putImageData(dst, 0, 0);
    out.toBlob((blob) => resolve(blob), "image/png");
  });
}

let isDrawingMask = false;
let lastMaskPos = null;

function getCanvasPoint(e) {
  const rect = el.editMaskCanvas.getBoundingClientRect();
  const scaleX = el.editMaskCanvas.width / rect.width;
  const scaleY = el.editMaskCanvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
    scale: Math.max(scaleX, scaleY),
  };
}

el.editMaskCanvas.addEventListener("pointerdown", (e) => {
  if (!state.editImageBlob) return;
  el.editMaskCanvas.setPointerCapture(e.pointerId);
  const mctx = el.editMaskCanvas.getContext("2d");
  state.maskHistory.push(mctx.getImageData(0, 0, el.editMaskCanvas.width, el.editMaskCanvas.height));
  if (state.maskHistory.length > 15) state.maskHistory.shift();
  isDrawingMask = true;
  state.maskHasStrokes = true;
  lastMaskPos = getCanvasPoint(e);
  drawMaskSegment(lastMaskPos, lastMaskPos);
});

el.editMaskCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawingMask) return;
  const pt = getCanvasPoint(e);
  drawMaskSegment(lastMaskPos, pt);
  lastMaskPos = pt;
});

function stopMaskDraw() {
  isDrawingMask = false;
  lastMaskPos = null;
}
el.editMaskCanvas.addEventListener("pointerup", stopMaskDraw);
el.editMaskCanvas.addEventListener("pointercancel", stopMaskDraw);

function drawMaskSegment(a, b) {
  const mctx = el.editMaskCanvas.getContext("2d");
  const radius = parseInt(el.brushSizeRange.value, 10) * b.scale;
  mctx.strokeStyle = "rgba(118, 185, 0, 0.72)";
  mctx.lineWidth = radius;
  mctx.lineCap = "round";
  mctx.lineJoin = "round";
  mctx.beginPath();
  mctx.moveTo(a.x, a.y);
  mctx.lineTo(b.x, b.y);
  mctx.stroke();
}

function renderGallery(images) {
  el.galleryCount.textContent = `${images.length} image${images.length === 1 ? "" : "s"}`;
  el.imgGallery.innerHTML = "";
  if (!images.length) {
    el.imgGallery.innerHTML = `<p class="hint">No offline images generated yet.</p>`;
    return;
  }
  for (const item of images) {
    const card = document.createElement("div");
    card.className = "gallery-card";
    card.innerHTML = `
      <img src="${item.url}" alt="${escapeHtml(item.prompt || item.filename)}" loading="lazy" />
      <div class="gallery-card-foot">
        <div class="gallery-prompt" title="${escapeHtml(item.prompt || "")}">${escapeHtml(item.prompt || item.filename)}</div>
        <div class="gallery-actions">
          <button type="button" class="link-btn face-img-btn" title="Run FaceDetailer on faces/eyes">Faces</button>
          <button type="button" class="link-btn refine-img-btn" title="Refine to Real Human look (FLUX.1-Krea)">Refine</button>
          <button type="button" class="link-btn edit-img-btn">Edit</button>
          <button type="button" class="link-btn use-prompt-btn">Prompt</button>
          <a class="link-btn" href="${item.url}" download="${escapeHtml(item.filename)}">Save</a>
          <button type="button" class="link-btn del-img-btn" style="color:var(--danger)">Del</button>
        </div>
      </div>
    `;
    card.querySelector("img").addEventListener("click", () => showPreviewImage(item));
    card.querySelector(".face-img-btn").addEventListener("click", () => {
      runImagePostProcess(item, "faces");
    });
    card.querySelector(".refine-img-btn").addEventListener("click", () => {
      runImagePostProcess(item, "refine");
    });
    card.querySelector(".edit-img-btn").addEventListener("click", async () => {
      const resp = await fetch(item.url);
      const blob = await resp.blob();
      loadSourceIntoEditor(blob, item.prompt || "");
    });
    card.querySelector(".use-prompt-btn").addEventListener("click", () => {
      el.imgPromptInput.value = item.prompt || "";
      el.imgPromptInput.focus();
    });
    card.querySelector(".del-img-btn").addEventListener("click", async () => {
      const res = await fetch(`/api/image/file/${encodeURIComponent(item.filename)}`, { method: "DELETE" });
      const data = await res.json();
      renderGallery(data.images || []);
    });
    el.imgGallery.appendChild(card);
  }
}

function syncIdentityEditUI() {
  const enabled = state.identityEditEnabled;
  for (const btn of [el.identityEditToggleBtn, el.quickIdentityToggleBtn, el.settingsIdentityToggleBtn]) {
    if (!btn) continue;
    btn.classList.toggle("is-enabled", enabled);
    btn.setAttribute("aria-pressed", enabled ? "true" : "false");
  }
  for (const label of [el.identityEditToggleText, el.settingsIdentityToggleText]) {
    if (!label) continue;
    label.textContent = enabled
      ? "Identity Edit: Enabled (FLUX Kontext)"
      : "Identity Edit: Disabled (Fast SDXL)";
  }
  if (el.quickIdentityToggleText) {
    el.quickIdentityToggleText.textContent = enabled
      ? "Identity Edit: ON (Kontext)"
      : "Identity Edit: OFF (Fast)";
  }

  const opts = Array.from(el.editModelSelect.options || []);
  for (const opt of opts) {
    const isKontext = opt.value.startsWith("kontext::") || opt.dataset.kind === "kontext";
    if (isKontext) {
      opt.disabled = !enabled;
    }
  }
  if (enabled) {
    const kOpt = opts.find((o) => o.value.startsWith("kontext::"));
    if (kOpt) el.editModelSelect.value = kOpt.value;
  } else {
    const fastOpt = opts.find((o) => !o.value.startsWith("kontext::") && o.value);
    if (fastOpt) el.editModelSelect.value = fastOpt.value;
  }
  setImgMode(state.imgMode);
}

function toggleIdentityEdit() {
  state.identityEditEnabled = !state.identityEditEnabled;
  localStorage.setItem("sparklocal_identity_edit", state.identityEditEnabled ? "true" : "false");
  syncIdentityEditUI();
}

function syncAutoRefineUI() {
  const on = state.autoRefineEnabled;
  if (el.autoRefineToggleBtn) {
    el.autoRefineToggleBtn.classList.toggle("is-enabled", on);
    el.autoRefineToggleBtn.setAttribute("aria-pressed", on ? "true" : "false");
  }
  if (el.autoRefineToggleText) {
    el.autoRefineToggleText.textContent = on
      ? "Real-Human Refiner: ON (FLUX-Krea)"
      : "Real-Human Refiner: OFF";
  }
}

function toggleAutoRefine() {
  state.autoRefineEnabled = !state.autoRefineEnabled;
  localStorage.setItem("sparklocal_auto_refine", state.autoRefineEnabled ? "true" : "false");
  syncAutoRefineUI();
}

function syncFaceDetailUI() {
  const on = state.faceDetailerEnabled;
  if (el.faceDetailToggleBtn) {
    el.faceDetailToggleBtn.classList.toggle("is-enabled", on);
    el.faceDetailToggleBtn.setAttribute("aria-pressed", on ? "true" : "false");
  }
  if (el.faceDetailToggleText) {
    el.faceDetailToggleText.textContent = on ? "FaceDetailer: ON" : "FaceDetailer: OFF";
  }
}

function toggleFaceDetailer() {
  state.faceDetailerEnabled = !state.faceDetailerEnabled;
  localStorage.setItem("sparklocal_face_detailer", state.faceDetailerEnabled ? "true" : "false");
  syncFaceDetailUI();
}

function syncCodingModeUI() {
  const on = state.codingModeEnabled;
  if (el.codingModeToggleBtn) {
    el.codingModeToggleBtn.classList.toggle("is-enabled", on);
    el.codingModeToggleBtn.setAttribute("aria-pressed", on ? "true" : "false");
  }
  if (el.codingModeToggleText) {
    el.codingModeToggleText.textContent = on
      ? "💻 Coding Mode: ON (8192 Full Code)"
      : "💻 Coding Mode: OFF";
  }
  if (on) {
    if (el.ctxRange) {
      el.ctxRange.value = "8192";
      el.ctxVal.textContent = "8192";
    }
    if (el.tempRange) {
      el.tempRange.value = "0.1";
      el.tempVal.textContent = "0.1";
    }
  }
}

function toggleCodingMode() {
  state.codingModeEnabled = !state.codingModeEnabled;
  localStorage.setItem("sparklocal_coding_mode", state.codingModeEnabled ? "true" : "false");
  if (!state.codingModeEnabled) {
    if (el.ctxRange) {
      el.ctxRange.value = "6144";
      el.ctxVal.textContent = "6144";
    }
    if (el.tempRange) {
      el.tempRange.value = "0.4";
      el.tempVal.textContent = "0.4";
    }
  } else {
    state.mode = "chat";
    document.querySelectorAll(".seg-btn[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === "chat"));
    if (el.modeHint) el.modeHint.textContent = "Coding Mode: 8192 ctx · Temp 0.1 · Full complete code";
  }
  syncCodingModeUI();
}

function updateLiveImageUI(ev) {
  const pct = Math.max(0, Math.min(100, Number(ev.percent ?? 0)));
  const stage = ev.stage || "Generating Image...";
  el.imgLiveStage.textContent = stage;
  el.imgLiveDetail.textContent = ev.detail || "";
  el.imgLivePercent.textContent = `${pct}%`;
  el.imgProgressFill.style.width = `${pct}%`;

  el.techPercent.textContent = `${pct}%`;
  el.techStage.textContent = stage.replace(/\.+$/, "");
  if (ev.model) el.techModel.textContent = ev.model;
  if (ev.gpu) el.techGpu.textContent = ev.gpu;
  if (ev.resolution) el.techResolution.textContent = ev.resolution;
  if (ev.total_steps) {
    const curStep = typeof ev.step === "number" ? ev.step : 0;
    el.techSteps.textContent = curStep > 0 ? `${curStep} / ${ev.total_steps}` : `— / ${ev.total_steps}`;
  }
  if (typeof ev.elapsed_sec === "number") {
    el.techElapsed.textContent = `${ev.elapsed_sec.toFixed(1)}s`;
  }
  if (ev.preview_data_url) {
    el.imgOrbStage.classList.add("hidden");
    el.imgLivePreview.src = ev.preview_data_url;
    el.imgLivePreview.classList.remove("hidden");
    el.imgLivePreviewBadge.classList.remove("hidden");
  }
}

async function generateOfflineImage(e) {
  e.preventDefault();
  if (state.generatingImage) return;
  const prompt = el.imgPromptInput.value.trim();
  if (!prompt) return;

  const isEdit = state.imgMode === "edit";
  if (isEdit && !state.editImageBlob) {
    el.imgStatusBar.classList.remove("hidden");
    el.imgStatusBar.classList.add("error");
    el.imgStatusBar.textContent = "Please upload or select an image to edit first.";
    return;
  }

  const [wStr, hStr] = (el.imgSizeSelect.value || "1920x1080").split("x");
  const wNum = parseInt(wStr, 10) || 1920;
  const hNum = parseInt(hStr, 10) || 1080;
  const usingKontext = isEdit && state.identityEditEnabled && (el.editModelSelect.value || "").startsWith("kontext::");
  const activeModelId = isEdit
    ? (usingKontext ? el.editModelSelect.value : (el.editModelSelect.value || el.imgModelSelect.value || ""))
    : (el.imgModelSelect.value || "");
  const activeModelName = activeModelId.split(/[\\/]/).pop()?.replace(/\.(safetensors|gguf)$/i, "") || "Local Model";

  state.generatingImage = true;
  state.imgAbortController = new AbortController();
  el.imgGenBtn.disabled = true;
  el.imgStatusBar.classList.add("hidden");
  el.imgStatusBar.classList.remove("error");
  el.imgPerfStats.textContent = isEdit ? "Editing offline…" : "Generating offline…";

  // Initialize ChatGPT-style Live Progress Panel immediately
  el.imgPreviewCard.classList.add("hidden");
  el.imgLivePanel.classList.remove("hidden", "is-complete", "is-error");
  el.imgOrbStage.classList.remove("hidden");
  el.imgLivePreview.classList.add("hidden");
  el.imgLivePreview.removeAttribute("src");
  el.imgLivePreviewBadge.classList.add("hidden");
  el.imgCompleteBanner.classList.add("hidden");
  el.imgCancelBtn.disabled = false;
  el.imgCancelBtn.classList.remove("hidden");
  el.imgLiveViewport.style.aspectRatio = `${wNum} / ${hNum}`;
  el.imgOrbCaption.textContent = isEdit
    ? (usingKontext ? "Applying FLUX.1-Kontext identity-preserving edit…" : "Applying fast SDXL edit on RTX GPU…")
    : `Synthesizing ${wNum}×${hNum} image on your local RTX GPU…`;

  updateLiveImageUI({
    percent: 0,
    stage: "Initializing AI Model...",
    detail: "Connecting to local SparkLocal GPU engine...",
    step: 0,
    total_steps: parseInt(el.imgStepsRange.value, 10),
    model: activeModelName,
    gpu: state.gpuName || "Detecting GPU...",
    resolution: `${wNum}×${hNum}`,
    elapsed_sec: 0.0,
  });

  try {
    let res;
    if (isEdit) {
      const form = new FormData();
      form.append("image", state.editImageBlob, "input.png");
      if (state.maskHasStrokes) {
        const maskBlob = await exportMaskPngBlob();
        if (maskBlob) form.append("mask", maskBlob, "mask.png");
      }
      form.append("model", activeModelId);
      form.append("prompt", prompt);
      form.append("negative_prompt", el.imgNegInput.value);
      form.append("width", wStr);
      form.append("height", hStr);
      form.append("steps", el.imgStepsRange.value);
      form.append("cfg_scale", el.imgCfgRange.value);
      form.append("strength", el.editStrengthRange.value);
      form.append("sampling_method", el.imgSamplerSelect.value);
      form.append("seed", el.imgSeedInput.value);
      res = await fetch("/api/image/edit", {
        method: "POST",
        body: form,
        signal: state.imgAbortController.signal,
      });
    } else {
      const lowModel = activeModelName.toLowerCase();
      const isFlux = lowModel.includes("flux");
      const isFastDistilled = lowModel.includes("lightning") || lowModel.includes("turbo") || lowModel.includes("lcm");
      res = await fetch("/api/image/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.imgAbortController.signal,
        body: JSON.stringify({
          model: el.imgModelSelect.value || "",
          prompt,
          negative_prompt: el.imgNegInput.value,
          width: wNum,
          height: hNum,
          steps: parseInt(el.imgStepsRange.value, 10),
          cfg_scale: parseFloat(el.imgCfgRange.value),
          sampling_method: el.imgSamplerSelect.value,
          scheduler: isFlux ? "simple" : (isFastDistilled ? "sgm_uniform" : "karras"),
          seed: parseInt(el.imgSeedInput.value, 10),
          auto_refine: state.autoRefineEnabled,
          face_detailer: state.faceDetailerEnabled,
        }),
      });
    }
    await consumeImageStreamResponse(res);
  } catch (err) {
    handleImageStreamError(err);
  } finally {
    state.generatingImage = false;
    state.imgAbortController = null;
    el.imgGenBtn.disabled = false;
    if (el.imgRefineBtn) el.imgRefineBtn.disabled = false;
    if (el.imgFaceDetailBtn) el.imgFaceDetailBtn.disabled = false;
  }
}

async function consumeImageStreamResponse(res) {
  if (!res.ok) throw new Error(`HTTP ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) continue;
      const evt = JSON.parse(line);
      if (evt.type === "progress") {
        updateLiveImageUI(evt);
      } else if (evt.type === "status") {
        updateLiveImageUI({ stage: evt.message, detail: evt.message });
      } else if (evt.type === "done") {
        updateLiveImageUI({
          percent: 100,
          stage: "Generation Complete",
          detail: `Finished in ${evt.image.elapsed_sec}s (${evt.image.width}×${evt.image.height})`,
          step: evt.image.steps,
          total_steps: evt.image.steps,
          model: evt.image.model,
          gpu: evt.image.gpu || state.gpuName,
          resolution: `${evt.image.width}×${evt.image.height}`,
          elapsed_sec: evt.image.elapsed_sec,
        });
        el.imgLivePanel.classList.add("is-complete");
        el.imgOrbStage.classList.add("hidden");
        el.imgCancelBtn.classList.add("hidden");
        el.imgLivePreviewBadge.classList.add("hidden");
        el.imgCompleteBanner.classList.remove("hidden");
        el.imgLivePreview.src = `${evt.image.url}?t=${Date.now()}`;
        el.imgLivePreview.classList.remove("hidden");
        el.imgPerfStats.textContent = `Completed in ${evt.image.elapsed_sec}s`;
        showPreviewImage(evt.image);
        renderGallery(evt.images || []);
        setTimeout(() => {
          if (!state.generatingImage) {
            el.imgLivePanel.classList.add("hidden");
          }
        }, 1400);
      } else if (evt.type === "error") {
        el.imgLivePanel.classList.add("is-error");
        el.imgOrbStage.classList.add("hidden");
        el.imgCancelBtn.classList.add("hidden");
        el.imgLiveStage.textContent = "Generation Failed";
        el.imgLiveDetail.textContent = evt.error;
        el.imgStatusBar.classList.remove("hidden");
        el.imgStatusBar.classList.add("error");
        el.imgStatusBar.textContent = `Error: ${evt.error}`;
        el.imgPerfStats.textContent = "Failed";
      }
    }
  }
}

function handleImageStreamError(err) {
  el.imgOrbStage.classList.add("hidden");
  el.imgCancelBtn.classList.add("hidden");
  if (err.name === "AbortError") {
    el.imgLivePanel.classList.add("is-error");
    el.imgLiveStage.textContent = "Generation Cancelled";
    el.imgLiveDetail.textContent = "Stopped by user and freed GPU VRAM.";
    el.imgPerfStats.textContent = "Cancelled";
  } else {
    const msg = formatRequestError(err);
    el.imgLivePanel.classList.add("is-error");
    el.imgLiveStage.textContent = "Connection / Engine Error";
    el.imgLiveDetail.textContent = msg;
    el.imgStatusBar.classList.remove("hidden");
    el.imgStatusBar.classList.add("error");
    el.imgStatusBar.textContent = `Error: ${msg}`;
    el.imgPerfStats.textContent = "";
  }
}

async function runImagePostProcess(item, kind) {
  if (!item?.filename || state.generatingImage) return;
  const isFaces = kind === "faces";
  const wNum = item.width || 1920;
  const hNum = item.height || 1080;

  state.generatingImage = true;
  state.imgAbortController = new AbortController();
  el.imgGenBtn.disabled = true;
  if (el.imgRefineBtn) el.imgRefineBtn.disabled = true;
  if (el.imgFaceDetailBtn) el.imgFaceDetailBtn.disabled = true;
  el.imgStatusBar.classList.add("hidden");
  el.imgStatusBar.classList.remove("error");
  el.imgPerfStats.textContent = isFaces ? "Running FaceDetailer…" : "Refining to Real Human look…";

  el.imgPreviewCard.classList.add("hidden");
  el.imgLivePanel.classList.remove("hidden", "is-complete", "is-error");
  el.imgOrbStage.classList.remove("hidden");
  el.imgLivePreview.classList.add("hidden");
  el.imgLivePreview.removeAttribute("src");
  el.imgLivePreviewBadge.classList.add("hidden");
  el.imgCompleteBanner.classList.add("hidden");
  el.imgCancelBtn.disabled = false;
  el.imgCancelBtn.classList.remove("hidden");
  el.imgLiveViewport.style.aspectRatio = `${wNum} / ${hNum}`;
  el.imgOrbCaption.textContent = isFaces
    ? "Detecting faces & running 768×768 localized FaceDetailer refinement…"
    : "Refining skin pores, eyes & lighting via FLUX.1-Krea (Real-Human Pass)…";

  updateLiveImageUI({
    percent: 0,
    stage: "Initializing AI Model...",
    detail: isFaces
      ? "Scanning faces via YuNet neural detector..."
      : "Preparing FLUX.1-Krea Real-Human Skin & DSLR Refiner...",
    step: 0,
    total_steps: isFaces ? 18 : 10,
    model: isFaces ? "FaceDetailer (YuNet + RealVisXL)" : "flux1-krea-dev (Real-Human Refiner)",
    gpu: state.gpuName || "Detecting GPU...",
    resolution: `${wNum}×${hNum}`,
    elapsed_sec: 0.0,
  });

  try {
    const endpoint = isFaces ? "/api/image/detail-faces" : "/api/image/refine";
    const body = isFaces
      ? { filename: item.filename, prompt: item.prompt || el.imgPromptInput.value.trim(), strength: 0.38, seed: -1 }
      : { filename: item.filename, prompt: item.prompt || el.imgPromptInput.value.trim(), strength: 0.30, steps: 10, guidance: 2.6, seed: -1 };
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.imgAbortController.signal,
      body: JSON.stringify(body),
    });
    await consumeImageStreamResponse(res);
  } catch (err) {
    handleImageStreamError(err);
  } finally {
    state.generatingImage = false;
    state.imgAbortController = null;
    el.imgGenBtn.disabled = false;
    if (el.imgRefineBtn) el.imgRefineBtn.disabled = false;
    if (el.imgFaceDetailBtn) el.imgFaceDetailBtn.disabled = false;
  }
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const form = new FormData();
  for (const file of fileList) {
    form.append("files", file);
  }
  showDocFeedback(`Indexing ${fileList.length} file(s)…`);
  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: form });
    const data = await res.json();
    renderDocuments(data.documents || []);
    if (data.errors?.length) {
      showDocFeedback(`Indexed ${data.indexed.length}; ${data.errors.length} failed (${data.errors[0].error})`, true);
    } else {
      showDocFeedback(`Indexed ${data.indexed.length} file(s) offline.`);
    }
  } catch (err) {
    showDocFeedback(`Upload error: ${err.message}`, true);
  }
}

async function indexFolder() {
  const folderPath = el.folderPathInput.value.trim();
  if (!folderPath) return;
  showDocFeedback("Scanning and indexing local folder…");
  try {
    const res = await fetch("/api/documents/folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: folderPath }),
    });
    const data = await res.json();
    if (!res.ok) {
      showDocFeedback(data.detail || "Failed to index folder", true);
      return;
    }
    renderDocuments(data.documents || []);
    showDocFeedback(`Folder ready: ${data.indexed.length} file(s) processed.`);
  } catch (err) {
    showDocFeedback(`Folder error: ${err.message}`, true);
  }
}

async function deleteDoc(docId) {
  const res = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
  const data = await res.json();
  renderDocuments(data.documents || []);
}

async function clearDocs() {
  await fetch("/api/documents/clear", { method: "POST" });
  renderDocuments([]);
  showDocFeedback("Knowledge base cleared.");
}

function appendMessageElement(role, initialText = "") {
  el.emptyState.classList.add("hidden");
  const card = document.createElement("div");
  card.className = `msg ${role}`;
  const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const roleHeader =
    role === "user"
      ? `<span>👤 You</span><span style="margin-left:auto;font-weight:500;opacity:0.65">${nowStr}</span>`
      : `<span>✦ SparkLocal AI</span><button type="button" class="link-btn teach-ai-btn" style="margin-left:12px;font-size:11.5px" title="Teach SparkLocal how to answer this question better">🎓 Teach AI</button><span style="margin-left:auto;font-weight:500;opacity:0.65">${nowStr}</span>`;
  card.innerHTML = `
    <div class="msg-role">${roleHeader}</div>
    <div class="msg-body"></div>
  `;
  if (role === "assistant") {
    card.querySelector(".teach-ai-btn")?.addEventListener("click", () => {
      const q = card.dataset.userPrompt || "";
      const a = card.dataset.rawReply || body.innerText || "";
      openTrainFromChat(q, a);
    });
  }
  const body = card.querySelector(".msg-body");
  body.innerHTML = role === "user" ? `<p>${escapeHtml(initialText).replace(/\n/g, "<br>")}</p>` : renderMarkdown(initialText);
  el.messages.appendChild(card);
  el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  return { card, body };
}

function setStreamingUI(active) {
  state.streaming = active;
  el.sendBtn.disabled = active;
  el.stopBtn.classList.toggle("hidden", !active);
}

async function sendPrompt(promptText) {
  const text = promptText.trim();
  if (!text || state.streaming) return;

  state.messages.push({ role: "user", content: text });
  appendMessageElement("user", text);
  el.promptInput.value = "";
  el.promptInput.style.height = "auto";

  const { card: assistantCard, body: assistantBody } = appendMessageElement("assistant", "Thinking…");
  assistantCard.dataset.userPrompt = text;
  let fullReply = "";
  let sources = [];

  setStreamingUI(true);
  state.abortController = new AbortController();
  el.perfStats.textContent = "Generating on local GPU…";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        model: el.modelSelect.value || "",
        messages: state.messages,
        mode: state.mode,
        temperature: parseFloat(el.tempRange.value),
        num_ctx: parseInt(el.ctxRange.value, 10),
        system_prompt: el.systemPromptInput.value,
        coding_mode: state.codingModeEnabled,
      }),
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.type === "sources") {
          sources = evt.sources || [];
        } else if (evt.type === "token") {
          fullReply += evt.token;
          assistantBody.innerHTML = renderMarkdown(fullReply);
          el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
        } else if (evt.type === "done") {
          if (evt.tokens_per_sec) {
            el.perfStats.textContent = `${evt.tokens} tokens · ${evt.tokens_per_sec} tok/s`;
          } else {
            el.perfStats.textContent = "";
          }
        } else if (evt.type === "error") {
          fullReply += `\n\n**Error:** ${evt.error}`;
          assistantBody.innerHTML = renderMarkdown(fullReply);
        }
      }
    }

    attachCopyHandlers(assistantBody);

    if (sources.length) {
      const box = document.createElement("div");
      box.className = "sources-box";
      for (const s of sources) {
        const pill = document.createElement("span");
        pill.className = "source-pill";
        pill.title = s.excerpt;
        pill.textContent = `[Source ${s.index}] ${s.filename} (#${s.chunk_index})`;
        box.appendChild(pill);
      }
      assistantCard.appendChild(box);
    }

    if (fullReply.trim()) {
      assistantCard.dataset.rawReply = fullReply;
      state.messages.push({ role: "assistant", content: fullReply });
    }
  } catch (err) {
    if (err.name === "AbortError") {
      if (fullReply.trim()) {
        state.messages.push({ role: "assistant", content: fullReply });
      }
      el.perfStats.textContent = "Stopped";
    } else {
      assistantBody.innerHTML = renderMarkdown(`**Error:** ${formatRequestError(err)}`);
      el.perfStats.textContent = "";
    }
  } finally {
    setStreamingUI(false);
    state.abortController = null;
  }
}

// Event Listeners
el.tabChatBtn.addEventListener("click", () => switchWorkspace("chat"));
el.tabVoiceBtn?.addEventListener("click", () => {
  switchWorkspace("voice");
  refreshVoiceCatalog();
});
el.tabImageBtn.addEventListener("click", () => switchWorkspace("image"));
el.tabMusicBtn.addEventListener("click", () => switchWorkspace("music"));
el.tabAppBtn?.addEventListener("click", () => switchWorkspace("app"));
el.tabTrainBtn?.addEventListener("click", () => switchWorkspace("train"));
el.tabToolsBtn?.addEventListener("click", () => switchWorkspace("tools"));
el.tabSettingsBtn?.addEventListener("click", () => switchWorkspace("settings"));
el.settingsIdentityToggleBtn?.addEventListener("click", toggleIdentityEdit);
el.goChatFromSettings?.addEventListener("click", () => switchWorkspace("chat"));
el.goImageFromSettings?.addEventListener("click", () => switchWorkspace("image"));
el.goMusicFromSettings?.addEventListener("click", () => switchWorkspace("music"));
el.goAppFromSettings?.addEventListener("click", () => switchWorkspace("app"));
el.goTrainFromSettings?.addEventListener("click", () => switchWorkspace("train"));
el.composerAttachBtn?.addEventListener("click", () => el.fileInput.click());

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
    el.modeHint.textContent = MODE_HINTS[state.mode];
  });
});

document.querySelectorAll("[data-prompt]").forEach((chip) => {
  chip.addEventListener("click", () => sendPrompt(chip.dataset.prompt));
});

document.querySelectorAll("[data-iprompt]").forEach((chip) => {
  chip.addEventListener("click", () => {
    el.imgPromptInput.value = chip.dataset.iprompt;
    el.imgPromptInput.focus();
  });
});

el.newChatBtn.addEventListener("click", () => {
  if (state.abortController) state.abortController.abort();
  state.messages = [];
  el.messages.innerHTML = "";
  el.emptyState.classList.remove("hidden");
  el.perfStats.textContent = "";
});

el.browseFilesBtn.addEventListener("click", () => el.fileInput.click());
el.fileInput.addEventListener("change", (e) => {
  uploadFiles(e.target.files);
  e.target.value = "";
});

el.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropZone.classList.add("dragover");
});
el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("dragover"));
el.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropZone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

el.indexFolderBtn.addEventListener("click", indexFolder);
el.clearDocsBtn.addEventListener("click", clearDocs);

el.importModelBtn.addEventListener("click", async () => {
  const path = el.ggufPathInput.value.trim();
  if (!path) return;
  el.modelFeedback.textContent = "Importing .gguf model…";
  el.modelFeedback.classList.remove("error", "hidden");
  try {
    const res = await fetch("/api/models/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const data = await res.json();
    if (!res.ok) {
      el.modelFeedback.textContent = data.detail || "Import failed";
      el.modelFeedback.classList.add("error");
      return;
    }
    el.modelFeedback.textContent = `Added ${data.imported.name} (${data.imported.size_gb} GB)`;
    el.ggufPathInput.value = "";
    await refreshStatus();
    el.modelSelect.value = data.imported.id;
  } catch (err) {
    el.modelFeedback.textContent = err.message;
    el.modelFeedback.classList.add("error");
  }
});

el.importImgModelBtn.addEventListener("click", async () => {
  const path = el.imgModelPathInput.value.trim();
  if (!path) return;
  el.imgModelFeedback.textContent = "Importing image model…";
  el.imgModelFeedback.classList.remove("error", "hidden");
  try {
    const res = await fetch("/api/image/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const data = await res.json();
    if (!res.ok) {
      el.imgModelFeedback.textContent = data.detail || "Import failed";
      el.imgModelFeedback.classList.add("error");
      return;
    }
    el.imgModelFeedback.textContent = `Added ${data.imported.name} (${data.imported.size_gb} GB)`;
    el.imgModelPathInput.value = "";
    await refreshStatus();
    el.imgModelSelect.value = data.imported.id;
  } catch (err) {
    el.imgModelFeedback.textContent = err.message;
    el.imgModelFeedback.classList.add("error");
  }
});

el.tempRange.addEventListener("input", () => (el.tempVal.textContent = el.tempRange.value));
el.ctxRange.addEventListener("input", () => (el.ctxVal.textContent = el.ctxRange.value));
el.imgStepsRange.addEventListener("input", () => (el.imgStepsVal.textContent = el.imgStepsRange.value));
el.imgCfgRange.addEventListener("input", () => (el.imgCfgVal.textContent = el.imgCfgRange.value));
el.imgModelSelect?.addEventListener("change", () => {
  state.lastSelectedImgModel = el.imgModelSelect.value || "";
  applyImgModelPreset();
});
el.brushSizeRange.addEventListener("input", () => (el.brushSizeVal.textContent = `${el.brushSizeRange.value}px`));
el.editStrengthRange.addEventListener("input", () => (el.editStrengthVal.textContent = el.editStrengthRange.value));
el.musicDurRange.addEventListener("input", () => (el.musicDurVal.textContent = `${el.musicDurRange.value}s`));
el.musicStepsRange.addEventListener("input", () => (el.musicStepsVal.textContent = el.musicStepsRange.value));
el.musicCfgRange.addEventListener("input", () => (el.musicCfgVal.textContent = `${el.musicCfgRange.value}.0`));

document.querySelectorAll(".lyric-tag-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tag = btn.dataset.tag;
    const cur = el.musicLyricsInput.value;
    el.musicLyricsInput.value = cur ? `${cur.trimEnd()}\n\n${tag}\n` : `${tag}\n`;
    el.musicLyricsInput.focus();
  });
});

document.querySelectorAll(".music-preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    el.musicPromptInput.value = btn.dataset.mprompt || "";
    el.musicLyricsInput.value = btn.dataset.mlyrics || "";
  });
});

el.musicForm.addEventListener("submit", generateOfflineMusic);
el.musicCancelBtn?.addEventListener("click", async () => {
  el.musicCancelBtn.disabled = true;
  if (state.musicAbortController) state.musicAbortController.abort();
  try {
    await fetch("/api/music/cancel", { method: "POST" });
  } catch {
    // Ignore disconnect errors while cancelling
  }
});

el.imgModeGenBtn.addEventListener("click", () => setImgMode("generate"));
el.imgModeEditBtn.addEventListener("click", () => setImgMode("edit"));
el.identityEditToggleBtn?.addEventListener("click", toggleIdentityEdit);
el.quickIdentityToggleBtn?.addEventListener("click", toggleIdentityEdit);
el.autoRefineToggleBtn?.addEventListener("click", toggleAutoRefine);
el.faceDetailToggleBtn?.addEventListener("click", toggleFaceDetailer);
el.codingModeToggleBtn?.addEventListener("click", toggleCodingMode);

el.imgCancelBtn?.addEventListener("click", async () => {
  el.imgCancelBtn.disabled = true;
  if (state.imgAbortController) state.imgAbortController.abort();
  try {
    await fetch("/api/image/cancel", { method: "POST" });
  } catch {
    // Ignore disconnect errors while cancelling
  }
});

el.imgRegenBtn?.addEventListener("click", () => {
  if (!state.generatingImage) {
    el.imgForm.requestSubmit();
  }
});

el.imgFaceDetailBtn?.addEventListener("click", () => {
  if (state.currentPreviewItem && !state.generatingImage) {
    runImagePostProcess(state.currentPreviewItem, "faces");
  }
});

el.imgRefineBtn?.addEventListener("click", () => {
  if (state.currentPreviewItem && !state.generatingImage) {
    runImagePostProcess(state.currentPreviewItem, "refine");
  }
});

el.imgFullscreenBtn?.addEventListener("click", () => {
  if (!state.currentPreviewItem) return;
  el.imgLightboxImg.src = `${state.currentPreviewItem.url}?t=${Date.now()}`;
  el.imgLightboxModal.classList.remove("hidden");
});

el.closeLightboxBtn?.addEventListener("click", () => el.imgLightboxModal.classList.add("hidden"));
el.imgLightboxModal?.querySelector(".lightbox-backdrop")?.addEventListener("click", () => {
  el.imgLightboxModal.classList.add("hidden");
});

el.uploadEditBtn.addEventListener("click", () => el.editFileInput.click());
el.editFileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) loadSourceIntoEditor(file);
  e.target.value = "";
});

el.undoMaskBtn.addEventListener("click", () => {
  if (!state.maskHistory.length) return;
  const prev = state.maskHistory.pop();
  el.editMaskCanvas.getContext("2d").putImageData(prev, 0, 0);
  if (!state.maskHistory.length) state.maskHasStrokes = false;
});

el.clearMaskBtn.addEventListener("click", clearEditorMask);

el.editPreviewBtn.addEventListener("click", async () => {
  if (!state.currentPreviewItem) return;
  const resp = await fetch(state.currentPreviewItem.url);
  const blob = await resp.blob();
  loadSourceIntoEditor(blob, state.currentPreviewItem.prompt || "");
});

el.promptInput.addEventListener("input", () => {
  el.promptInput.style.height = "auto";
  el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 160)}px`;
});

el.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt(el.promptInput.value);
  }
});

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendPrompt(el.promptInput.value);
});

el.imgForm.addEventListener("submit", generateOfflineImage);

el.imgPromptInput?.addEventListener("focus", () => prewarmPromptEnhancer());
el.imgPromptInput?.addEventListener("input", () => prewarmPromptEnhancer());
el.imgEnhanceBtn?.addEventListener("mouseenter", () => prewarmPromptEnhancer());

el.imgEnhanceBtn?.addEventListener("click", async () => {
  const raw = el.imgPromptInput.value.trim();
  if (!raw) {
    el.imgStatusBar.classList.remove("hidden");
    el.imgStatusBar.classList.add("error");
    el.imgStatusBar.textContent = "Please write a short idea first (English, Hindi, or Hinglish), then click Enhance Prompt.";
    return;
  }
  const origBtn = el.imgEnhanceBtn.textContent;
  el.imgEnhanceBtn.disabled = true;
  el.imgEnhanceBtn.textContent = "✨ Enhancing…";
  el.imgStatusBar.classList.remove("hidden", "error");
  el.imgStatusBar.textContent = "Connecting offline Qwen2.5 LLM…";
  let streamed = "";
  let gotFirstToken = false;
  try {
    const res = await fetch("/api/image/enhance-prompt-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: raw,
        style: el.imgEnhanceStyleSelect?.value || "dslr",
        mode: state.imgMode,
        model: el.modelSelect?.value || "",
      }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalEvent = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.type === "status") {
          if (state.imgMode === "generate" && evt.negative_prompt) {
            el.imgNegInput.value = evt.negative_prompt;
          }
          if (!gotFirstToken) {
            el.imgStatusBar.textContent = evt.stage === "loading"
              ? `Loading ${evt.model || "Qwen2.5"} into GPU…`
              : `✨ Writing prompt via ${evt.model || "Qwen2.5"}…`;
          }
        } else if (evt.type === "token") {
          if (!gotFirstToken) {
            gotFirstToken = true;
            el.imgStatusBar.textContent = "✨ Streaming DSLR prompt…";
          }
          streamed += evt.delta || "";
          const live = streamed.replace(/^["'\s]+/, "").replace(/\s+/g, " ");
          if (live) el.imgPromptInput.value = live;
        } else if (evt.type === "error") {
          throw new Error(evt.error || "Prompt enhance failed.");
        } else if (evt.type === "done") {
          finalEvent = evt;
        }
      }
    }

    if (!finalEvent?.enhanced_prompt) {
      throw new Error("Local LLM returned an empty enhanced prompt.");
    }
    el.imgPromptInput.value = finalEvent.enhanced_prompt;
    if (state.imgMode === "generate" && finalEvent.negative_prompt) {
      el.imgNegInput.value = finalEvent.negative_prompt;
    }
    el.imgStatusBar.innerHTML = `✨ Enhanced via <strong>${escapeHtml(finalEvent.model_used || "local LLM")}</strong> in ${finalEvent.elapsed_sec}s · <button type="button" id="revertEnhanceBtn" class="link-btn">Undo</button>`;
    document.getElementById("revertEnhanceBtn")?.addEventListener("click", () => {
      el.imgPromptInput.value = raw;
      el.imgStatusBar.classList.add("hidden");
    });
  } catch (err) {
    el.imgPromptInput.value = raw;
    el.imgStatusBar.classList.add("error");
    el.imgStatusBar.textContent = `Enhance failed: ${formatRequestError(err)}`;
  } finally {
    el.imgEnhanceBtn.disabled = false;
    el.imgEnhanceBtn.textContent = origBtn;
  }
});

el.stopBtn.addEventListener("click", () => {
  if (state.abortController) state.abortController.abort();
});

// ==================== CHATGPT-STYLE OFFLINE VOICE MODE ====================
const VOICE_EMOTION_DEFAULTS = {
  natural: { exag: 0.55, engage: 0.52, vari: 0.78, speed: 1.0, pitch: 0.0 },
  cheerful: { exag: 1.15, engage: 0.48, vari: 0.88, speed: 1.06, pitch: 0.5 },
  empathetic: { exag: 0.88, engage: 0.62, vari: 0.72, speed: 0.94, pitch: -0.3 },
  dramatic: { exag: 1.55, engage: 0.42, vari: 0.95, speed: 0.96, pitch: 0.0 },
  calm: { exag: 0.30, engage: 0.65, vari: 0.62, speed: 0.92, pitch: -0.5 },
  romantic: { exag: 0.95, engage: 0.58, vari: 0.75, speed: 0.90, pitch: -0.4 },
};

function syncVoiceSliderLabels() {
  if (!el.voiceExagRange) return;
  el.voiceExagVal.textContent = Number(el.voiceExagRange.value).toFixed(2);
  el.voiceEngageVal.textContent = Number(el.voiceEngageRange.value).toFixed(2);
  el.voiceVarVal.textContent = Number(el.voiceVarRange.value).toFixed(2);
  el.voiceSpeedVal.textContent = `${Number(el.voiceSpeedRange.value).toFixed(2)}x`;
  el.voicePitchVal.textContent = `${Number(el.voicePitchRange.value).toFixed(1)} st`;
  el.voicePauseVal.textContent = `${el.voicePauseRange.value} ms`;
}

function setVoiceUIState(mode, subtitle = null) {
  state.voiceState = mode;
  if (!el.voiceStageCard) return;
  el.voiceStageCard.dataset.state = mode;
  const glyphMap = { idle: "🎙️", listening: "👂", thinking: "✨", speaking: "🔊" };
  const titleMap = {
    idle: "Ready for Live Voice Chat",
    listening: "Listening… Speak Naturally",
    thinking: "Thinking & Composing Voice…",
    speaking: "Speaking Offline…",
  };
  const glyphEl = el.voiceOrbCore?.querySelector(".voice-orb-glyph");
  if (glyphEl) glyphEl.textContent = glyphMap[mode] || "🎙️";
  el.voiceStateLabel.textContent = titleMap[mode] || "Ready";
  if (subtitle !== null) {
    el.voiceLiveSubtitle.textContent = subtitle;
  }

  if (mode === "listening") {
    el.voiceTalkBtn.textContent = "📤 Send Now";
    el.voiceInterruptBtn.classList.remove("hidden");
  } else if (mode === "thinking" || mode === "speaking") {
    el.voiceTalkBtn.textContent = "🎙️ Talking Active";
    el.voiceInterruptBtn.classList.remove("hidden");
  } else {
    el.voiceTalkBtn.textContent = "🎙️ Start Speaking";
    el.voiceInterruptBtn.classList.add("hidden");
    resetVoiceOrbMeter();
  }
}

function resetVoiceOrbMeter() {
  if (state.voiceAnimFrame) {
    cancelAnimationFrame(state.voiceAnimFrame);
    state.voiceAnimFrame = null;
  }
  if (el.voiceOrbCore) el.voiceOrbCore.style.transform = "";
  el.voiceLiveEq?.querySelectorAll("span").forEach((bar) => {
    bar.style.height = "8px";
  });
}

function animateVoiceBars(analyser) {
  if (!analyser) return;
  const data = new Uint8Array(analyser.frequencyBinCount);
  const bars = Array.from(el.voiceLiveEq?.querySelectorAll("span") || []);
  const tick = () => {
    if (state.voiceState !== "listening" && state.voiceState !== "speaking") {
      resetVoiceOrbMeter();
      return;
    }
    analyser.getByteFrequencyData(data);
    let sum = 0;
    for (let i = 0; i < Math.min(32, data.length); i++) sum += data[i];
    const avg = sum / (Math.min(32, data.length) * 255);
    if (el.voiceOrbCore) {
      el.voiceOrbCore.style.transform = `scale(${(1 + avg * 0.28).toFixed(3)})`;
    }
    bars.forEach((bar, idx) => {
      const bin = data[(idx * 2 + 1) % data.length] / 255;
      const h = Math.max(8, Math.round(8 + bin * 28));
      bar.style.height = `${h}px`;
    });
    state.voiceAnimFrame = requestAnimationFrame(tick);
  };
  state.voiceAnimFrame = requestAnimationFrame(tick);
}

async function refreshVoiceCatalog() {
  if (!el.voicePresetSelect) return;
  try {
    const res = await fetch("/api/voice/voices");
    const data = await res.json();
    const prev = el.voicePresetSelect.value;
    el.voicePresetSelect.innerHTML = "";

    const samples = data.samples || [];
    if (samples.length) {
      const grpCustom = document.createElement("optgroup");
      grpCustom.label = "Custom Cloned Voices (Your Samples)";
      for (const s of samples) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `🧬 ${s.name} (Cloned Sample)`;
        grpCustom.appendChild(opt);
      }
      el.voicePresetSelect.appendChild(grpCustom);
    }

    const grpPreset = document.createElement("optgroup");
    grpPreset.label = "Built-In Male & Female Voices";
    for (const p of data.presets || []) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      grpPreset.appendChild(opt);
    }
    el.voicePresetSelect.appendChild(grpPreset);

    if (prev && Array.from(el.voicePresetSelect.options).some((o) => o.value === prev)) {
      el.voicePresetSelect.value = prev;
    }
    renderVoiceSamplesList(samples);
  } catch {}
}

function renderVoiceSamplesList(samples) {
  if (!el.voiceSamplesList) return;
  el.voiceSamplesList.innerHTML = "";
  if (!samples.length) {
    el.voiceSamplesList.innerHTML = `<li class="hint">No custom voice samples uploaded yet.</li>`;
    return;
  }
  const activeId = el.voicePresetSelect.value;
  for (const s of samples) {
    const li = document.createElement("li");
    li.className = `voice-sample-row${activeId === s.id ? " active" : ""}`;
    li.innerHTML = `
      <div class="doc-meta" title="${escapeHtml(s.filename)}">
        <span class="doc-name">🧬 ${escapeHtml(s.name)}</span>
        <span class="doc-sub">${s.size_kb} KB · Ready to clone</span>
      </div>
      <div style="display:flex;gap:6px">
        <button type="button" class="link-btn use-sample-btn">Use</button>
        <button type="button" class="doc-del del-sample-btn" title="Delete sample">✕</button>
      </div>
    `;
    li.querySelector(".use-sample-btn").addEventListener("click", () => {
      el.voicePresetSelect.value = s.id;
      if (el.voiceEngineModeSelect.value === "fast") el.voiceEngineModeSelect.value = "auto";
      renderVoiceSamplesList(samples);
    });
    li.querySelector(".del-sample-btn").addEventListener("click", async () => {
      await fetch(`/api/voice/samples/${encodeURIComponent(s.filename)}`, { method: "DELETE" });
      await refreshVoiceCatalog();
    });
    el.voiceSamplesList.appendChild(li);
  }
}

async function uploadVoiceSampleFile(fileOrBlob, filename = "custom_voice.wav") {
  el.voiceSampleFeedback.textContent = "Processing voice sample for offline cloning…";
  el.voiceSampleFeedback.classList.remove("hidden", "error");
  const fd = new FormData();
  fd.append("file", fileOrBlob, filename);
  try {
    const res = await fetch("/api/voice/samples", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to upload sample");
    el.voiceSampleFeedback.textContent = `Cloned voice ready: ${data.uploaded.name}`;
    await refreshVoiceCatalog();
    el.voicePresetSelect.value = data.uploaded.id;
    renderVoiceSamplesList(data.samples || []);
  } catch (err) {
    el.voiceSampleFeedback.textContent = err.message;
    el.voiceSampleFeedback.classList.add("error");
  }
}

function renderVoiceTranscript() {
  if (!el.voiceTranscript) return;
  el.voiceTurnCount.textContent = `${Math.ceil(state.voiceMessages.length / 2)} turn${Math.ceil(state.voiceMessages.length / 2) === 1 ? "" : "s"}`;
  if (!state.voiceMessages.length) {
    el.voiceTranscript.innerHTML = `<p class="hint">Your spoken questions and expressive AI voice replies appear here automatically.</p>`;
    return;
  }
  el.voiceTranscript.innerHTML = "";
  for (const m of state.voiceMessages) {
    const card = document.createElement("div");
    card.className = `voice-bubble ${m.role}`;
    const label = m.role === "user" ? "👤 You" : `🎙️ SparkLocal Voice${m.engine_used ? ` · ${m.engine_used}` : ""}`;
    const replayBtn = (m.audioUrls?.length || m.audioUrl)
      ? `<button type="button" class="link-btn replay-voice-btn">🔊 Replay</button>`
      : "";
    card.innerHTML = `
      <div class="voice-bubble-head">
        <span>${escapeHtml(label)}</span>
        <span>${replayBtn}</span>
      </div>
      <div class="voice-bubble-text">${escapeHtml(m.content)}</div>
    `;
    card.querySelector(".replay-voice-btn")?.addEventListener("click", () => {
      const urls = m.audioUrls?.length ? m.audioUrls : [m.audioUrl];
      playVoiceReplySequence(urls, false);
    });
    el.voiceTranscript.appendChild(card);
  }
  el.voiceTranscript.scrollTop = el.voiceTranscript.scrollHeight;
}

function playVoiceReplyAudio(url, autoContinue = false) {
  return playVoiceReplySequence([url], autoContinue);
}

function playVoiceReplySequence(urls, autoContinue = false) {
  const list = (urls || []).filter(Boolean);
  if (!list.length) return Promise.resolve();
  return (async () => {
    for (let i = 0; i < list.length; i++) {
      await _playSingleAudioUrl(list[i], autoContinue && i === list.length - 1);
    }
  })();
}

function _playSingleAudioUrl(url, autoContinue = false) {
  return new Promise((resolve) => {
    const audio = el.voiceAudioPlayer;
    if (!audio) return resolve();
    if (!state.voiceAudioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.voiceAudioCtx = new AC();
    }
    if (state.voiceAudioCtx.state === "suspended") {
      state.voiceAudioCtx.resume().catch(() => {});
    }
    if (!state.voiceMediaSource) {
      state.voiceMediaSource = state.voiceAudioCtx.createMediaElementSource(audio);
      state.voicePlayAnalyser = state.voiceAudioCtx.createAnalyser();
      state.voicePlayAnalyser.fftSize = 128;
      state.voiceMediaSource.connect(state.voicePlayAnalyser);
      state.voicePlayAnalyser.connect(state.voiceAudioCtx.destination);
    }

    const cleanup = () => {
      audio.onended = null;
      audio.onerror = null;
      resetVoiceOrbMeter();
      if (state.voiceState === "speaking") {
        setVoiceUIState("idle");
      }
      resolve();
    };

    audio.onended = () => {
      cleanup();
      if (autoContinue && state.voiceSessionActive && state.voiceAutoLoop && state.workspace === "voice") {
        startVoiceListening();
      }
    };
    audio.onerror = cleanup;

    setVoiceUIState("speaking", el.voiceLiveSubtitle.textContent);
    animateVoiceBars(state.voicePlayAnalyser);
    audio.src = `${url}?t=${Date.now()}`;
    audio.play().catch(cleanup);
  });
}

function stopVoiceSession(keepSubtitle = false) {
  state.voiceSessionActive = false;
  if (state.voiceAbortController) {
    state.voiceAbortController.abort();
    state.voiceAbortController = null;
  }
  if (state.voiceRecorder && state.voiceRecorder.state !== "inactive") {
    try {
      state.voiceRecorder.onstop = null;
      state.voiceRecorder.stop();
    } catch {}
  }
  state.voiceRecorder = null;
  if (state.voiceMicStream) {
    state.voiceMicStream.getTracks().forEach((t) => t.stop());
    state.voiceMicStream = null;
  }
  if (el.voiceAudioPlayer && !el.voiceAudioPlayer.paused) {
    el.voiceAudioPlayer.pause();
    el.voiceAudioPlayer.currentTime = 0;
  }
  setVoiceUIState("idle", keepSubtitle ? el.voiceLiveSubtitle.textContent : "Voice chat paused. Tap the orb anytime to talk again.");
}

async function startVoiceListening() {
  if (state.voiceState === "listening" || state.voiceState === "thinking") return;
  if (el.voiceAudioPlayer && !el.voiceAudioPlayer.paused) {
    el.voiceAudioPlayer.pause();
  }
  state.voiceSessionActive = true;
  setVoiceUIState("listening", "Listening… speak naturally (auto-sends when you pause).");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    state.voiceMicStream = stream;

    const AC = window.AudioContext || window.webkitAudioContext;
    if (!state.voiceAudioCtx) state.voiceAudioCtx = new AC();
    if (state.voiceAudioCtx.state === "suspended") await state.voiceAudioCtx.resume();
    const src = state.voiceAudioCtx.createMediaStreamSource(stream);
    const analyser = state.voiceAudioCtx.createAnalyser();
    analyser.fftSize = 256;
    src.connect(analyser);

    const chunks = [];
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "audio/webm";
    const recorder = new MediaRecorder(stream, { mimeType });
    state.voiceRecorder = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };

    const startedAt = performance.now();
    let speechStarted = false;
    let lastLoudAt = performance.now();
    let finished = false;
    const timeData = new Uint8Array(analyser.fftSize);
    const freqData = new Uint8Array(analyser.frequencyBinCount);
    const bars = Array.from(el.voiceLiveEq?.querySelectorAll("span") || []);

    const finishRecording = (shouldSend) => {
      if (finished) return;
      finished = true;
      resetVoiceOrbMeter();
      try { src.disconnect(); } catch {}
      stream.getTracks().forEach((t) => t.stop());
      state.voiceMicStream = null;
      if (!shouldSend) {
        setVoiceUIState("idle");
        return;
      }
      const blob = new Blob(chunks, { type: mimeType });
      submitVoiceTurn({ audioBlob: blob });
    };

    recorder.onstop = () => finishRecording(state.voiceSessionActive);
    recorder.start(100);

    const monitor = () => {
      if (finished || state.voiceState !== "listening") return;
      analyser.getByteTimeDomainData(timeData);
      analyser.getByteFrequencyData(freqData);
      let sq = 0;
      for (let i = 0; i < timeData.length; i++) {
        const v = (timeData[i] - 128) / 128;
        sq += v * v;
      }
      const rms = Math.sqrt(sq / timeData.length);
      const now = performance.now();

      if (el.voiceOrbCore) {
        el.voiceOrbCore.style.transform = `scale(${(1 + Math.min(0.32, rms * 2.2)).toFixed(3)})`;
      }
      bars.forEach((bar, idx) => {
        const bin = freqData[(idx * 2 + 1) % freqData.length] / 255;
        bar.style.height = `${Math.max(8, Math.round(8 + bin * 28))}px`;
      });

      if (rms > 0.025) {
        speechStarted = true;
        lastLoudAt = now;
      }
      if (state.voiceAutoLoop && speechStarted && now - startedAt > 420 && now - lastLoudAt > 520) {
        if (recorder.state !== "inactive") recorder.stop();
        return;
      }
      if (now - startedAt > 45000) {
        if (recorder.state !== "inactive") recorder.stop();
        return;
      }
      state.voiceAnimFrame = requestAnimationFrame(monitor);
    };
    state.voiceAnimFrame = requestAnimationFrame(monitor);
  } catch (err) {
    state.voiceSessionActive = false;
    setVoiceUIState("idle", `Microphone error: ${err.message}. You can also type below to speak.`);
  }
}

async function submitVoiceTurn({ audioBlob = null, textPrompt = "" }) {
  if (state.voiceState === "thinking") return;
  state.voiceAbortController = new AbortController();
  setVoiceUIState("thinking", textPrompt ? `You: "${textPrompt}"` : "Understanding speech & thinking…");
  el.voicePerfStats.textContent = "Processing voice turn locally…";

  const fd = new FormData();
  if (audioBlob) fd.append("audio", audioBlob, "mic_turn.webm");
  fd.append("text_prompt", textPrompt);
  fd.append("messages_json", JSON.stringify(state.voiceMessages.slice(-12).map((m) => ({ role: m.role, content: m.content }))));
  fd.append("model", el.voiceModelSelect?.value || el.modelSelect.value || "");
  fd.append("voice_id", el.voicePresetSelect?.value || "kokoro:af_heart");
  fd.append("emotion", el.voiceEmotionSelect?.value || "natural");
  fd.append("exaggeration", el.voiceExagRange?.value || "0.55");
  fd.append("engagement", el.voiceEngageRange?.value || "0.52");
  fd.append("variation", el.voiceVarRange?.value || "0.78");
  fd.append("speed", el.voiceSpeedRange?.value || "1.0");
  fd.append("pitch", el.voicePitchRange?.value || "0.0");
  fd.append("pause_ms", el.voicePauseRange?.value || "160");
  fd.append("engine", el.voiceEngineModeSelect?.value || "auto");
  fd.append("language", el.voiceLangSelect?.value || "auto");
  fd.append("persona_prompt", el.voicePersonaInput?.value || "");

  let heardText = textPrompt;
  let replyText = "";
  const chunkUrls = [];
  let totalAudioDur = 0;
  let lastEngineUsed = "";
  let streamEnded = false;
  const audioQueue = [];
  let playingQueue = false;
  let queueIdleResolve = null;

  const drainAudioQueue = async () => {
    if (playingQueue) return;
    playingQueue = true;
    try {
      while (audioQueue.length > 0) {
        if (state.voiceAbortController?.signal.aborted) break;
        const url = audioQueue.shift();
        await _playSingleAudioUrl(url, false);
      }
    } finally {
      playingQueue = false;
      if (queueIdleResolve && audioQueue.length === 0) {
        queueIdleResolve();
        queueIdleResolve = null;
      }
    }
  };

  try {
    const res = await fetch("/api/voice/turn", {
      method: "POST",
      body: fd,
      signal: state.voiceAbortController.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.type === "stage") {
          if (audioQueue.length === 0 && !playingQueue) {
            el.voiceLiveSubtitle.textContent = evt.detail || "";
          }
        } else if (evt.type === "transcript") {
          heardText = evt.text;
          state.voiceMessages.push({ role: "user", content: heardText });
          renderVoiceTranscript();
          el.voiceLiveSubtitle.textContent = `You: "${heardText}"`;
        } else if (evt.type === "token") {
          replyText += evt.token;
          el.voiceLiveSubtitle.textContent = replyText;
        } else if (evt.type === "audio_chunk") {
          chunkUrls.push(evt.url);
          totalAudioDur += Number(evt.duration_sec || 0);
          if (evt.engine_used) lastEngineUsed = evt.engine_used;
          el.voicePerfStats.textContent = `Live streaming · chunk #${(evt.chunk_index ?? 0) + 1} (${evt.elapsed_sec}s TTS)`;
          audioQueue.push(evt.url);
          drainAudioQueue();
        } else if (evt.type === "audio") {
          state.voiceMessages.push({
            role: "assistant",
            content: evt.reply || replyText,
            audioUrl: evt.url,
            audioUrls: [evt.url],
            engine_used: evt.engine_used,
          });
          renderVoiceTranscript();
          el.voicePerfStats.textContent = `${evt.duration_sec}s audio · ${evt.elapsed_sec}s TTS`;
          await _playSingleAudioUrl(evt.url, true);
        } else if (evt.type === "done" && evt.chunked) {
          streamEnded = true;
          state.voiceMessages.push({
            role: "assistant",
            content: evt.reply || replyText,
            audioUrl: chunkUrls[0] || "",
            audioUrls: chunkUrls.slice(),
            engine_used: lastEngineUsed || "Kokoro-82M (Instant Live Stream)",
          });
          renderVoiceTranscript();
          el.voicePerfStats.textContent = `${totalAudioDur.toFixed(1)}s audio · ${chunkUrls.length} live chunks`;
          if (playingQueue || audioQueue.length > 0) {
            await new Promise((resolve) => {
              queueIdleResolve = resolve;
            });
          }
          if (state.voiceSessionActive && state.voiceAutoLoop && state.workspace === "voice" && !state.voiceAbortController?.signal.aborted) {
            startVoiceListening();
          }
        } else if (evt.type === "error") {
          throw new Error(evt.error || "Voice turn failed.");
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      setVoiceUIState("idle", "Voice turn interrupted.");
    } else {
      const msg = formatRequestError(err);
      setVoiceUIState("idle", `Error: ${msg}`);
      el.voicePerfStats.textContent = "Error";
    }
  } finally {
    state.voiceAbortController = null;
  }
}

el.voiceModelSelect?.addEventListener("change", () => {
  _lastVoicePrewarmMs = 0;
  if (state.workspace === "voice") prewarmVoiceMode();
});

el.voiceEmotionSelect?.addEventListener("change", () => {
  const p = VOICE_EMOTION_DEFAULTS[el.voiceEmotionSelect.value];
  if (!p) return;
  el.voiceExagRange.value = p.exag;
  el.voiceEngageRange.value = p.engage;
  el.voiceVarRange.value = p.vari;
  el.voiceSpeedRange.value = p.speed;
  el.voicePitchRange.value = p.pitch;
  syncVoiceSliderLabels();
});

[el.voiceExagRange, el.voiceEngageRange, el.voiceVarRange, el.voiceSpeedRange, el.voicePitchRange, el.voicePauseRange]
  .filter(Boolean)
  .forEach((inp) => inp.addEventListener("input", syncVoiceSliderLabels));

el.voiceAutoLoopBtn?.addEventListener("click", () => {
  state.voiceAutoLoop = !state.voiceAutoLoop;
  el.voiceAutoLoopBtn.classList.toggle("is-enabled", state.voiceAutoLoop);
  el.voiceAutoLoopBtn.setAttribute("aria-pressed", String(state.voiceAutoLoop));
  el.voiceAutoLoopText.textContent = state.voiceAutoLoop ? "Hands-Free Loop: ON" : "Hands-Free Loop: OFF";
});

el.voiceOrbBtn?.addEventListener("click", () => {
  if (state.voiceState === "idle") {
    startVoiceListening();
  } else if (state.voiceState === "listening" && state.voiceRecorder?.state !== "inactive") {
    state.voiceRecorder.stop();
  } else {
    stopVoiceSession();
  }
});

el.voiceTalkBtn?.addEventListener("click", () => {
  if (state.voiceState === "idle") {
    startVoiceListening();
  } else if (state.voiceState === "listening" && state.voiceRecorder?.state !== "inactive") {
    state.voiceRecorder.stop();
  }
});

el.voiceInterruptBtn?.addEventListener("click", () => stopVoiceSession());

el.voiceClearBtn?.addEventListener("click", () => {
  state.voiceMessages = [];
  renderVoiceTranscript();
  el.voiceLiveSubtitle.textContent = "Transcript cleared. Tap the glowing orb to start talking.";
});

el.voiceTestBtn?.addEventListener("click", async () => {
  if (state.voiceState !== "idle") stopVoiceSession();
  const vid = el.voicePresetSelect?.value || "kokoro:af_heart";
  const isHindi = el.voiceLangSelect?.value === "hi" || vid.includes("hf_") || vid.includes("hm_") || vid.includes("hindi");
  const sampleLine = isHindi
    ? "नमस्ते! मैं स्पार्कलोकल वॉइस हूँ। बताइए, आज मैं आपकी क्या मदद कर सकती हूँ?"
    : "Hey there! I am SparkLocal Voice, running 100 percent offline with natural emotion and smooth tone.";
  setVoiceUIState("thinking", "Generating voice preview…");
  try {
    const res = await fetch("/api/voice/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: sampleLine,
        voice_id: vid,
        emotion: el.voiceEmotionSelect?.value || "natural",
        exaggeration: parseFloat(el.voiceExagRange?.value || "0.55"),
        engagement: parseFloat(el.voiceEngageRange?.value || "0.52"),
        variation: parseFloat(el.voiceVarRange?.value || "0.78"),
        speed: parseFloat(el.voiceSpeedRange?.value || "1.0"),
        pitch: parseFloat(el.voicePitchRange?.value || "0.0"),
        pause_ms: parseInt(el.voicePauseRange?.value || "160", 10),
        engine: el.voiceEngineModeSelect?.value || "auto",
        language: el.voiceLangSelect?.value || "auto",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Preview failed");
    el.voiceLiveSubtitle.textContent = sampleLine;
    el.voicePerfStats.textContent = `${data.engine_used} · ${data.elapsed_sec}s`;
    await playVoiceReplyAudio(data.url, false);
  } catch (err) {
    setVoiceUIState("idle", `Preview error: ${formatRequestError(err)}`);
  }
});

el.uploadVoiceSampleBtn?.addEventListener("click", () => el.voiceSampleInput?.click());
el.voiceSampleInput?.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) uploadVoiceSampleFile(f, f.name);
  e.target.value = "";
});

el.recordVoiceSampleBtn?.addEventListener("click", async () => {
  if (state.voiceRecordingSample) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.voiceRecordingSample = true;
    const chunks = [];
    const rec = new MediaRecorder(stream);
    rec.ondataavailable = (ev) => {
      if (ev.data?.size) chunks.push(ev.data);
    };
    el.recordVoiceSampleBtn.disabled = true;
    let left = 8;
    el.recordVoiceSampleBtn.textContent = `Recording ${left}s…`;
    const timer = setInterval(() => {
      left -= 1;
      if (left > 0) el.recordVoiceSampleBtn.textContent = `Recording ${left}s…`;
    }, 1000);
    rec.onstop = async () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      state.voiceRecordingSample = false;
      el.recordVoiceSampleBtn.disabled = false;
      el.recordVoiceSampleBtn.textContent = "Record 8s";
      const blob = new Blob(chunks, { type: "audio/webm" });
      await uploadVoiceSampleFile(blob, `my_voice_${Date.now()}.webm`);
    };
    rec.start();
    setTimeout(() => {
      if (rec.state !== "inactive") rec.stop();
    }, 8000);
  } catch (err) {
    state.voiceRecordingSample = false;
    el.voiceSampleFeedback.textContent = `Mic error: ${err.message}`;
    el.voiceSampleFeedback.classList.remove("hidden");
    el.voiceSampleFeedback.classList.add("error");
  }
});

el.voiceTextForm?.addEventListener("submit", (e) => {
  e.preventDefault();
  const txt = el.voiceTextInput.value.trim();
  if (!txt) return;
  el.voiceTextInput.value = "";
  submitVoiceTurn({ textPrompt: txt });
});

syncVoiceSliderLabels();
syncIdentityEditUI();
syncAutoRefineUI();
syncFaceDetailUI();
syncCodingModeUI();
refreshStatus();
refreshDocuments();
refreshGallery();
refreshMusicGallery();
refreshAppsGallery();
refreshTrainState();
refreshVoiceCatalog();
setInterval(refreshStatus, 5000);

// === ANDROID APP BUILDER (APK STUDIO) ===
function syncAppRefineUI() {
  if (!el.appRefineToggleBtn || !el.appRefineToggleText) return;
  el.appRefineToggleBtn.classList.toggle("is-enabled", state.appRefineMode);
  el.appRefineToggleBtn.setAttribute("aria-pressed", String(state.appRefineMode));
  el.appRefineToggleText.textContent = state.appRefineMode ? "Update Current App: ON" : "Update Current App: OFF";
}

function showAppStatus(msg, isError = false) {
  if (!el.appStatusBar) return;
  el.appStatusBar.textContent = msg;
  el.appStatusBar.classList.remove("hidden", "error");
  if (isError) el.appStatusBar.classList.add("error");
}

function clearAppStatus() {
  if (!el.appStatusBar) return;
  el.appStatusBar.classList.add("hidden");
  el.appStatusBar.textContent = "";
}

function setAppLiveProgress(pct, stageTitle, detail, techStage) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  if (el.appLivePercent) el.appLivePercent.textContent = `${clamped}%`;
  if (el.appProgressFill) el.appProgressFill.style.width = `${clamped}%`;
  if (el.appLiveStage && stageTitle) el.appLiveStage.textContent = stageTitle;
  if (el.appLiveDetail && detail) el.appLiveDetail.textContent = detail;
  if (el.appTechPercent) el.appTechPercent.textContent = `${clamped}%`;
  if (el.appTechStage && techStage) el.appTechStage.textContent = techStage;
}

function showAppResult(meta, code) {
  if (!meta || !el.appResultCard) return;
  state.currentAppMeta = meta;
  el.appResultCard.classList.remove("hidden");
  el.appResultTitle.textContent = `${meta.app_name || meta.filename} · ${meta.filename}`;
  el.appResultMeta.textContent = `${meta.package_id} · v${meta.version_name || "1.0.0"} · ${meta.size_mb} MB · Signed v2+v3 (${meta.mode === "native" ? "Native Java" : "Mobile WebApp"})`;
  el.appDownloadApkLink.href = meta.apk_url;
  el.appDownloadApkLink.download = meta.filename;
  if (meta.zip_url) {
    el.appDownloadZipLink.href = meta.zip_url;
    el.appDownloadZipLink.download = meta.zip_filename || `${meta.slug || "app"}_source.zip`;
    el.appDownloadZipLink.classList.remove("hidden");
  } else {
    el.appDownloadZipLink.classList.add("hidden");
  }
  if (el.appAdbInstallBtn) {
    el.appAdbInstallBtn.classList.toggle("hidden", !state.adbConnected);
  }
  if (typeof code === "string" && el.appCodeEditor) {
    el.appCodeEditor.value = code;
    el.appEditorLabel.textContent =
      meta.mode === "native" ? "MainActivity.java (Native Android SDK)" : "assets/www/index.html (Mobile WebApp)";
  }
  if (meta.mode === "webapp" && meta.preview_url) {
    el.appPhoneFrame.classList.remove("hidden");
    el.appNativePreviewNote.classList.add("hidden");
    el.appPhoneFrame.src = `${meta.preview_url}?t=${Date.now()}`;
  } else {
    el.appPhoneFrame.classList.add("hidden");
    el.appNativePreviewNote.classList.remove("hidden");
    el.appPhoneFrame.src = "about:blank";
  }
  if (el.appRefineToggleBtn && el.appCodeEditor?.value.trim()) {
    el.appRefineToggleBtn.classList.remove("hidden");
    syncAppRefineUI();
  }
}

async function loadAppIntoEditor(item) {
  if (!item?.slug) return;
  try {
    const res = await fetch(`/api/apps/source/${encodeURIComponent(item.slug)}`);
    if (!res.ok) throw new Error("Source project not found on disk.");
    const src = await res.json();
    if (el.appNameInput) el.appNameInput.value = src.app_name || item.app_name || "SparkApp";
    if (el.appPackageInput) el.appPackageInput.value = src.package_id || item.package_id || "";
    if (el.appVersionInput) el.appVersionInput.value = src.version_name || item.version_name || "1.0.0";
    if (el.appModeSelect && src.mode) el.appModeSelect.value = src.mode;
    if (el.appAccentInput && src.accent_hex) el.appAccentInput.value = src.accent_hex;
    if (el.appInternetCheck) el.appInternetCheck.checked = Boolean(src.allow_internet);
    state.appRefineMode = true;
    showAppResult(item, src.code || "");
    el.appResultCard.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showAppStatus(err.message, true);
  }
}

async function refreshAppsGallery() {
  if (!el.appGallery) return;
  try {
    const res = await fetch("/api/apps/gallery");
    const data = await res.json();
    const items = data.apps || [];
    el.appGalleryCount.textContent = `${items.length} build${items.length === 1 ? "" : "s"}`;
    el.appGallery.innerHTML = "";
    if (!items.length) {
      el.appGallery.innerHTML = '<p class="hint">No compiled .apk builds yet. Describe any app above to build your first Android .apk offline!</p>';
      return;
    }
    for (const item of items) {
      const card = document.createElement("div");
      card.className = "music-card";
      const info = document.createElement("div");
      info.className = "music-card-info";
      const title = document.createElement("div");
      title.className = "music-card-title";
      title.textContent = `${item.app_name || item.filename} (${item.size_mb || "?"} MB)`;
      const meta = document.createElement("div");
      meta.className = "small-label";
      meta.textContent = `${item.package_id || "com.sparklocal.app"} · v${item.version_name || "1.0.0"} · ${item.mode === "native" ? "Native Java" : "WebApp APK"}`;
      info.appendChild(title);
      info.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "music-card-actions";

      const dlBtn = document.createElement("a");
      dlBtn.className = "btn btn-primary btn-sm";
      dlBtn.href = item.apk_url;
      dlBtn.download = item.filename;
      dlBtn.textContent = "⬇ .apk";
      actions.appendChild(dlBtn);

      if (item.slug) {
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "btn btn-secondary btn-sm";
        editBtn.textContent = "Open / Edit";
        editBtn.addEventListener("click", () => loadAppIntoEditor(item));
        actions.appendChild(editBtn);
      }

      if (state.adbConnected) {
        const adbBtn = document.createElement("button");
        adbBtn.type = "button";
        adbBtn.className = "btn btn-secondary btn-sm";
        adbBtn.textContent = "📲 ADB";
        adbBtn.addEventListener("click", () => installApkViaAdb(item.filename));
        actions.appendChild(adbBtn);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-secondary btn-sm";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/apps/file/${encodeURIComponent(item.filename)}`, { method: "DELETE" });
        refreshAppsGallery();
      });
      actions.appendChild(delBtn);

      card.appendChild(info);
      card.appendChild(actions);
      el.appGallery.appendChild(card);
    }
  } catch {}
}

async function installApkViaAdb(filename) {
  if (!filename) return;
  showAppStatus(`Installing ${filename} onto connected Android phone via ADB…`);
  try {
    const res = await fetch("/api/apps/adb-install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "ADB install failed.");
    showAppStatus(`Installed ${filename} on your phone (${data.output || "Success"})!`);
  } catch (err) {
    showAppStatus(`ADB Error: ${err.message}`, true);
  }
}

async function runAppStream(endpoint, payload) {
  if (state.buildingApp) return;
  state.buildingApp = true;
  state.appAbortController = new AbortController();
  clearAppStatus();

  el.appBuildBtn.disabled = true;
  if (el.appRecompileBtn) el.appRecompileBtn.disabled = true;
  el.appLivePanel.classList.remove("hidden");
  el.appLiveLog.textContent = "";
  el.appLiveTokens.textContent = "0 tokens";
  el.appTechModel.textContent = (payload.model || "Qwen2.5-7B").replace(/^gguf::.*[/\\]/, "");
  el.appTechPkg.textContent = payload.package_id || "(auto)";
  el.appTechToolchain.textContent = "Android SDK";
  setAppLiveProgress(2, "Initializing Android App Builder…", "Connecting to offline compiler & AI…", "Initializing");

  const startMs = performance.now();
  const elapsedTimer = setInterval(() => {
    if (el.appTechElapsed) {
      el.appTechElapsed.textContent = `${((performance.now() - startMs) / 1000).toFixed(1)}s`;
    }
  }, 200);

  let generatedStream = "";

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.appAbortController.signal,
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.type === "progress") {
          const titleMap = {
            initializing: "Initializing Toolchain…",
            generating_code: "AI Writing App Source Code…",
            repairing_code: "Auto-Fixing Java Compiler Issue…",
            scaffolding: "Scaffolding Android Project & Icon…",
            compiling_resources: "Compiling Manifest & Icons (aapt2)…",
            compiling_java: "Compiling Android Classes (javac)…",
            dexing_apk: "Building classes.dex (d8)…",
            signing_apk: "Aligning & Signing Final .apk…",
            verifying_apk: "Verifying APK Signature & Source ZIP…",
          };
          setAppLiveProgress(
            evt.percent ?? 10,
            titleMap[evt.stage] || "Building Android APK…",
            evt.detail || "",
            evt.stage || "Building"
          );
          if (evt.model) el.appTechModel.textContent = evt.model;
          if (evt.package_id) el.appTechPkg.textContent = evt.package_id;
          if (evt.toolchain) el.appTechToolchain.textContent = evt.toolchain;
          if (evt.detail && !["generating_code"].includes(evt.stage)) {
            el.appLiveLog.textContent += `\n[SparkAPK] ${evt.detail}\n`;
            el.appLiveLog.scrollTop = el.appLiveLog.scrollHeight;
          }
        } else if (evt.type === "code_token") {
          generatedStream += evt.token;
          if (evt.tokens % 6 === 0 || evt.tokens < 20) {
            el.appLiveLog.textContent = generatedStream.slice(-3600);
            el.appLiveLog.scrollTop = el.appLiveLog.scrollHeight;
            el.appLiveTokens.textContent = `${evt.tokens} tokens`;
            setAppLiveProgress(evt.percent ?? 25, "AI Writing App Source Code…", "Generating offline mobile UI & logic…", "Codegen");
          }
        } else if (evt.type === "done") {
          setAppLiveProgress(100, "Compiled Signed .apk Ready!", `${evt.app?.filename || "App.apk"} built in ${evt.elapsed_sec}s`, "Completed");
          el.appPerfStats.textContent = `APK Ready · ${evt.app?.size_mb || "?"} MB · ${evt.elapsed_sec}s`;
          showAppResult(evt.app, evt.code);
          refreshAppsGallery();
          showAppStatus(`Built ${evt.app?.filename} (${evt.app?.size_mb} MB) in ${evt.elapsed_sec}s!`);
        } else if (evt.type === "error") {
          throw new Error(evt.error || "APK build failed.");
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      setAppLiveProgress(0, "Build Cancelled", "Stopped by user.", "Cancelled");
      showAppStatus("APK build cancelled.", true);
    } else {
      showAppStatus(`Build Failed: ${formatRequestError(err)}`, true);
    }
  } finally {
    clearInterval(elapsedTimer);
    state.buildingApp = false;
    state.appAbortController = null;
    el.appBuildBtn.disabled = false;
    if (el.appRecompileBtn) el.appRecompileBtn.disabled = false;
  }
}

document.querySelectorAll("[data-aprompt]").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (el.appPromptInput) el.appPromptInput.value = chip.dataset.aprompt || "";
    if (el.appNameInput && chip.dataset.aname) el.appNameInput.value = chip.dataset.aname;
    el.appPromptInput?.focus();
  });
});

el.appRefineToggleBtn?.addEventListener("click", () => {
  state.appRefineMode = !state.appRefineMode;
  syncAppRefineUI();
});

el.appCancelBtn?.addEventListener("click", async () => {
  state.appAbortController?.abort();
  await fetch("/api/apps/cancel", { method: "POST" }).catch(() => {});
});

el.appRefreshPreviewBtn?.addEventListener("click", () => {
  if (state.currentAppMeta?.preview_url && el.appPhoneFrame) {
    el.appPhoneFrame.src = `${state.currentAppMeta.preview_url}?t=${Date.now()}`;
  }
});

el.appCopyCodeBtn?.addEventListener("click", async () => {
  if (!el.appCodeEditor?.value) return;
  await navigator.clipboard.writeText(el.appCodeEditor.value);
  el.appCopyCodeBtn.textContent = "Copied!";
  setTimeout(() => {
    el.appCopyCodeBtn.textContent = "Copy Code";
  }, 1500);
});

el.appAdbInstallBtn?.addEventListener("click", () => {
  if (state.currentAppMeta?.filename) {
    installApkViaAdb(state.currentAppMeta.filename);
  }
});

el.appForm?.addEventListener("submit", (e) => {
  e.preventDefault();
  const prompt = el.appPromptInput?.value.trim() || "";
  if (!prompt) return;
  const existingCode = state.appRefineMode && el.appCodeEditor ? el.appCodeEditor.value : "";
  runAppStream("/api/apps/build", {
    prompt,
    model: el.appModelSelect?.value || el.modelSelect?.value || "",
    app_name: el.appNameInput?.value.trim() || "SparkApp",
    package_id: el.appPackageInput?.value.trim() || "",
    version_name: el.appVersionInput?.value.trim() || "1.0.0",
    mode: el.appModeSelect?.value || "webapp",
    accent_hex: el.appAccentInput?.value || "#7c3aed",
    allow_internet: Boolean(el.appInternetCheck?.checked),
    existing_code: existingCode,
    num_ctx: 8192,
  });
});

el.appRecompileBtn?.addEventListener("click", () => {
  const code = el.appCodeEditor?.value || "";
  if (!code.trim()) return;
  runAppStream("/api/apps/recompile", {
    app_name: el.appNameInput?.value.trim() || "SparkApp",
    package_id: el.appPackageInput?.value.trim() || "",
    version_name: el.appVersionInput?.value.trim() || "1.0.0",
    mode: el.appModeSelect?.value || "webapp",
    accent_hex: el.appAccentInput?.value || "#7c3aed",
    allow_internet: Boolean(el.appInternetCheck?.checked),
    code,
  });
});

// === INDUSTRY AI TRAINING STUDIO ===
let _trainBaseCatalog = [];

function showTrainFeedback(msg, isError = false) {
  if (!el.trainFeedback) return;
  el.trainFeedback.textContent = msg;
  el.trainFeedback.classList.remove("hidden", "error");
  if (isError) el.trainFeedback.classList.add("error");
}

function openTrainFromChat(question, reply) {
  switchWorkspace("train");
  if (el.trainSftPromptInput) el.trainSftPromptInput.value = question || "";
  if (el.trainSftResponseInput) el.trainSftResponseInput.value = reply || "";
  if (el.trainDpoPromptInput) el.trainDpoPromptInput.value = question || "";
  if (el.trainDpoRejectedInput) el.trainDpoRejectedInput.value = reply || "";
  if (el.trainEvalPromptInput && question) el.trainEvalPromptInput.value = question;
  el.trainSftResponseInput?.focus();
  showTrainFeedback("Loaded chat message! Edit Ideal Answer & click Save SFT Example (or switch to DPO tab to fix a bad reply).");
}

function renderTrainLossChart(points) {
  const svg = el.trainLossSvg;
  if (!svg) return;
  if (!points || !points.length) {
    svg.innerHTML = `<text x="320" y="84" text-anchor="middle" fill="#64748b" font-size="13">Loss curve appears here as training steps run…</text>`;
    return;
  }
  const w = 640;
  const h = 160;
  const padX = 36;
  const padY = 18;
  const losses = points.map((p) => Number(p.loss || 0));
  const minL = Math.min(...losses);
  const maxL = Math.max(...losses, minL + 0.05);
  const span = Math.max(0.01, maxL - minL);

  const coords = points.map((p, idx) => {
    const x = points.length === 1 ? padX + (w - 2 * padX) / 2 : padX + (idx / (points.length - 1)) * (w - 2 * padX);
    const y = h - padY - ((Number(p.loss) - minL) / span) * (h - 2 * padY);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const last = coords[coords.length - 1].split(",");
  const area = `${padX},${h - padY} ${coords.join(" ")} ${last[0]},${h - padY}`;
  svg.innerHTML = `
    <defs>
      <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#a855f7" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
      </linearGradient>
    </defs>
    <line x1="${padX}" y1="${padY}" x2="${padX}" y2="${h - padY}" stroke="rgba(148,163,184,0.22)" />
    <line x1="${padX}" y1="${h - padY}" x2="${w - padX}" y2="${h - padY}" stroke="rgba(148,163,184,0.22)" />
    <text x="6" y="${padY + 6}" fill="#94a3b8" font-size="10">${maxL.toFixed(2)}</text>
    <text x="6" y="${h - padY}" fill="#94a3b8" font-size="10">${minL.toFixed(2)}</text>
    <polygon points="${area}" fill="url(#lossGrad)" />
    <polyline fill="none" stroke="#c084fc" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="${coords.join(" ")}" />
    <circle cx="${last[0]}" cy="${last[1]}" r="4.5" fill="#38bdf8" />
  `;
}

function syncBaseDownloadBtn() {
  if (!el.trainBaseSelect || !el.trainDownloadBaseBtn) return;
  const chosen = _trainBaseCatalog.find((b) => b.id === el.trainBaseSelect.value);
  if (!chosen) return;
  if (chosen.downloaded) {
    el.trainDownloadBaseBtn.textContent = "✓ Base Weights Ready (Offline)";
    el.trainDownloadBaseBtn.disabled = false;
    el.trainDownloadBaseBtn.classList.remove("btn-primary");
    el.trainDownloadBaseBtn.classList.add("btn-secondary");
  } else {
    el.trainDownloadBaseBtn.textContent = `⬇ Download ${chosen.id} (~${chosen.size_gb} GB)`;
    el.trainDownloadBaseBtn.disabled = false;
  }
}

async function refreshTrainState() {
  try {
    const res = await fetch("/api/train/state");
    if (!res.ok) return;
    const data = await res.json();
    const settings = data.settings || {};

    if (el.trainApplyToggleBtn && el.trainApplyToggleText) {
      const on = settings.apply_trained_style !== false;
      el.trainApplyToggleBtn.classList.toggle("is-enabled", on);
      el.trainApplyToggleBtn.setAttribute("aria-pressed", String(on));
      el.trainApplyToggleText.textContent = on ? "Apply Trained Style: ON" : "Apply Trained Style: OFF";
    }
    if (el.trainLoraScaleRange && el.trainLoraScaleVal) {
      const sc = Number(settings.lora_scale ?? 1.0);
      el.trainLoraScaleRange.value = String(sc);
      el.trainLoraScaleVal.textContent = `${sc.toFixed(2)}×`;
    }

    _trainBaseCatalog = data.base_models || [];
    if (el.trainBaseSelect) {
      const prevBase = el.trainBaseSelect.value;
      el.trainBaseSelect.innerHTML = "";
      for (const b of _trainBaseCatalog) {
        const opt = document.createElement("option");
        opt.value = b.id;
        opt.textContent = `${b.downloaded ? "✓ " : "⬇ "}${b.label}`;
        el.trainBaseSelect.appendChild(opt);
      }
      if (prevBase && _trainBaseCatalog.some((b) => b.id === prevBase)) {
        el.trainBaseSelect.value = prevBase;
      }
      syncBaseDownloadBtn();
    }

    const adapters = data.adapters || [];
    if (el.trainActiveLoraSelect) {
      el.trainActiveLoraSelect.innerHTML = `<option value="">None (Base Model Weights)</option>`;
      for (const a of adapters) {
        const opt = document.createElement("option");
        opt.value = a.filename;
        opt.textContent = `${a.run_name || a.filename} (${a.base_family || "1.5B"} · ${a.algorithm || "SFT"} · ${a.size_mb || "?"} MB)`;
        el.trainActiveLoraSelect.appendChild(opt);
      }
      el.trainActiveLoraSelect.value = settings.active_lora || "";
    }

    const rules = data.rules || [];
    if (el.trainRulesCount) el.trainRulesCount.textContent = `${rules.filter((r) => r.enabled).length}/${rules.length} active`;
    if (el.trainRulesList) {
      el.trainRulesList.innerHTML = "";
      for (const r of rules) {
        const li = document.createElement("li");
        li.className = "train-item-card";
        li.innerHTML = `
          <label style="display:flex;gap:8px;align-items:flex-start;flex:1;cursor:pointer">
            <input type="checkbox" class="rule-toggle" ${r.enabled ? "checked" : ""} style="margin-top:3px" />
            <div class="train-item-body">
              <div class="train-item-title">${escapeHtml(r.title)}</div>
              <div class="train-item-sub">${escapeHtml(r.instruction)}</div>
            </div>
          </label>
          <button type="button" class="btn btn-secondary btn-sm del-rule-btn">✕</button>
        `;
        li.querySelector(".rule-toggle").addEventListener("change", async (e) => {
          await fetch(`/api/train/rules/${encodeURIComponent(r.id)}/toggle`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: e.target.checked }),
          });
          refreshTrainState();
        });
        li.querySelector(".del-rule-btn").addEventListener("click", async () => {
          await fetch(`/api/train/rules/${encodeURIComponent(r.id)}`, { method: "DELETE" });
          refreshTrainState();
        });
        el.trainRulesList.appendChild(li);
      }
    }

    const sft = data.sft_examples || [];
    const dpo = data.dpo_pairs || [];
    if (el.trainDatasetCount) el.trainDatasetCount.textContent = `${sft.length} SFT · ${dpo.length} DPO`;
    if (el.trainPerfStats) el.trainPerfStats.textContent = `${rules.filter((r) => r.enabled).length} Rules · ${sft.length + dpo.length} Examples · ${adapters.length} LoRA`;
    if (el.trainDatasetList) {
      el.trainDatasetList.innerHTML = "";
      if (!sft.length && !dpo.length) {
        el.trainDatasetList.innerHTML = `<p class="hint">No training examples yet. Add SFT Q&amp;A examples, DPO Chosen/Rejected pairs, or click Auto-Generate Data above.</p>`;
      }
      for (const ex of sft) {
        const card = document.createElement("div");
        card.className = "train-item-card";
        card.innerHTML = `
          <div class="train-item-body">
            <div class="train-item-title"><span class="train-badge-tag">SFT · ${escapeHtml(ex.category || "General")}</span>${escapeHtml(ex.prompt)}</div>
            <div class="train-item-sub">→ ${escapeHtml(ex.response)}</div>
          </div>
          <button type="button" class="btn btn-secondary btn-sm del-sft-btn">Delete</button>
        `;
        card.querySelector(".del-sft-btn").addEventListener("click", async () => {
          await fetch(`/api/train/examples/${encodeURIComponent(ex.id)}`, { method: "DELETE" });
          refreshTrainState();
        });
        el.trainDatasetList.appendChild(card);
      }
      for (const p of dpo) {
        const card = document.createElement("div");
        card.className = "train-item-card";
        card.innerHTML = `
          <div class="train-item-body">
            <div class="train-item-title"><span class="train-badge-tag dpo">DPO</span>${escapeHtml(p.prompt)}</div>
            <div class="train-item-sub">✅ <strong>Chosen:</strong> ${escapeHtml(p.chosen)}\n❌ <strong>Rejected:</strong> ${escapeHtml(p.rejected)}</div>
          </div>
          <button type="button" class="btn btn-secondary btn-sm del-dpo-btn">Delete</button>
        `;
        card.querySelector(".del-dpo-btn").addEventListener("click", async () => {
          await fetch(`/api/train/dpo/${encodeURIComponent(p.id)}`, { method: "DELETE" });
          refreshTrainState();
        });
        el.trainDatasetList.appendChild(card);
      }
    }

    if (el.trainAdaptersCount) el.trainAdaptersCount.textContent = `${adapters.length} adapter${adapters.length === 1 ? "" : "s"}`;
    if (el.trainAdaptersList) {
      el.trainAdaptersList.innerHTML = "";
      if (!adapters.length) {
        el.trainAdaptersList.innerHTML = `<p class="hint">No compiled GGUF LoRA adapters yet. Train with PyTorch CUDA above to generate one.</p>`;
      }
      for (const a of adapters) {
        const isActive = settings.active_lora === a.filename;
        const card = document.createElement("div");
        card.className = "music-card";
        card.innerHTML = `
          <div class="music-card-info">
            <div class="music-card-title">${isActive ? "✨ [ACTIVE] " : ""}${escapeHtml(a.run_name || a.filename)} (${a.size_mb || "?"} MB)</div>
            <div class="small-label">${escapeHtml(a.base_family || "qwen2.5-1.5b")} · ${escapeHtml(a.algorithm || "SFT")} · ${a.examples_count || "?"} ex · Loss ${a.initial_loss ?? "—"} → ${a.final_loss ?? "—"}</div>
          </div>
          <div class="music-card-actions">
            <button type="button" class="btn ${isActive ? "btn-secondary" : "btn-primary"} btn-sm activate-lora-btn">${isActive ? "Disable" : "Activate in Chat"}</button>
            <button type="button" class="btn btn-secondary btn-sm del-lora-btn">Delete</button>
          </div>
        `;
        card.querySelector(".activate-lora-btn").addEventListener("click", async () => {
          await fetch("/api/train/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active_lora: isActive ? "" : a.filename }),
          });
          refreshTrainState();
        });
        card.querySelector(".del-lora-btn").addEventListener("click", async () => {
          await fetch(`/api/train/adapters/${encodeURIComponent(a.filename)}`, { method: "DELETE" });
          refreshTrainState();
        });
        el.trainAdaptersList.appendChild(card);
      }
    }
  } catch {}
}

document.querySelectorAll(".train-subtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".train-subtab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const t = btn.dataset.traintab;
    el.trainSftPane?.classList.toggle("hidden", t !== "sft");
    el.trainDpoPane?.classList.toggle("hidden", t !== "dpo");
    el.trainSynthPane?.classList.toggle("hidden", t !== "synth");
  });
});

document.querySelectorAll("[data-trule-title]").forEach((chip) => {
  chip.addEventListener("click", async () => {
    await fetch("/api/train/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: chip.dataset.truleTitle, instruction: chip.dataset.truleBody, enabled: true }),
    });
    refreshTrainState();
  });
});

el.trainApplyToggleBtn?.addEventListener("click", async () => {
  const next = !el.trainApplyToggleBtn.classList.contains("is-enabled");
  await fetch("/api/train/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ apply_trained_style: next }),
  });
  refreshTrainState();
});

el.trainActiveLoraSelect?.addEventListener("change", async () => {
  await fetch("/api/train/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ active_lora: el.trainActiveLoraSelect.value }),
  });
  refreshTrainState();
});

el.trainLoraScaleRange?.addEventListener("input", () => {
  if (el.trainLoraScaleVal) el.trainLoraScaleVal.textContent = `${Number(el.trainLoraScaleRange.value).toFixed(2)}×`;
});
el.trainLoraScaleRange?.addEventListener("change", async () => {
  await fetch("/api/train/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lora_scale: parseFloat(el.trainLoraScaleRange.value) }),
  });
});

el.trainBaseSelect?.addEventListener("change", syncBaseDownloadBtn);
el.trainPresetSelect?.addEventListener("change", () => {
  const p = el.trainPresetSelect.value;
  if (p === "quick") {
    el.trainEpochsInput.value = "2";
    el.trainRankSelect.value = "4";
    el.trainLrSelect.value = "0.0003";
  } else if (p === "deep") {
    el.trainEpochsInput.value = "5";
    el.trainRankSelect.value = "16";
    el.trainLrSelect.value = "0.0001";
  } else {
    el.trainEpochsInput.value = "3";
    el.trainRankSelect.value = "8";
    el.trainLrSelect.value = "0.0002";
  }
});

el.trainAddRuleBtn?.addEventListener("click", async () => {
  const title = el.trainRuleTitleInput?.value.trim() || "Custom Rule";
  const instruction = el.trainRuleBodyInput?.value.trim() || "";
  if (!instruction) return;
  await fetch("/api/train/rules", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, instruction, enabled: true }),
  });
  el.trainRuleTitleInput.value = "";
  el.trainRuleBodyInput.value = "";
  refreshTrainState();
});

el.trainAddSftBtn?.addEventListener("click", async () => {
  const prompt = el.trainSftPromptInput?.value.trim() || "";
  const response = el.trainSftResponseInput?.value.trim() || "";
  const category = el.trainSftCatInput?.value.trim() || "General";
  if (!prompt || !response) return showTrainFeedback("Enter both User Question and Ideal Answer.", true);
  await fetch("/api/train/examples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, response, category, enabled: true }),
  });
  el.trainSftPromptInput.value = "";
  el.trainSftResponseInput.value = "";
  showTrainFeedback("Saved SFT training example! Active immediately in Chat & ready for LoRA fine-tuning.");
  refreshTrainState();
});

el.trainAddDpoBtn?.addEventListener("click", async () => {
  const prompt = el.trainDpoPromptInput?.value.trim() || "";
  const rejected = el.trainDpoRejectedInput?.value.trim() || "";
  const chosen = el.trainDpoChosenInput?.value.trim() || "";
  if (!prompt || !rejected || !chosen) return showTrainFeedback("Enter Question, Rejected Answer, and Chosen Answer.", true);
  await fetch("/api/train/dpo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, chosen, rejected, enabled: true }),
  });
  el.trainDpoPromptInput.value = "";
  el.trainDpoRejectedInput.value = "";
  el.trainDpoChosenInput.value = "";
  showTrainFeedback("Saved DPO Preference Pair! Ready for preference alignment.");
  refreshTrainState();
});

el.trainImportJsonlBtn?.addEventListener("click", () => el.trainJsonlInput?.click());
el.trainJsonlInput?.addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  const res = await fetch("/api/train/import-jsonl", { method: "POST", body: fd });
  const data = await res.json();
  e.target.value = "";
  if (!res.ok) return showTrainFeedback(data.detail || "Import failed.", true);
  showTrainFeedback(`Imported ${data.sft_added} SFT examples & ${data.dpo_added} DPO pairs!`);
  refreshTrainState();
});

el.trainSynthBtn?.addEventListener("click", async () => {
  const topic = el.trainSynthTopicInput?.value.trim() || "";
  if (!topic) return showTrainFeedback("Describe a topic/domain for synthetic data generation.", true);
  el.trainSynthBtn.disabled = true;
  el.trainSynthBtn.textContent = "Generating…";
  try {
    const res = await fetch("/api/train/generate-synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic,
        style_goal: el.trainSynthStyleInput?.value.trim() || "",
        count: parseInt(el.trainSynthCountInput?.value || "6", 10),
        model: el.trainSynthModelSelect?.value || el.modelSelect?.value || "",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Synthetic generation failed.");
    showTrainFeedback(`Generated & added ${data.added_count} synthetic SFT examples!`);
    refreshTrainState();
  } catch (err) {
    showTrainFeedback(err.message, true);
  } finally {
    el.trainSynthBtn.disabled = false;
    el.trainSynthBtn.textContent = "✨ Generate Training Examples";
  }
});

el.trainDownloadBaseBtn?.addEventListener("click", async () => {
  const baseId = el.trainBaseSelect?.value || "qwen2.5-1.5b";
  el.trainDownloadBaseBtn.disabled = true;
  el.trainBaseDownloadInfo?.classList.remove("hidden");
  el.trainBaseDownloadInfo.textContent = `Starting download for ${baseId}…`;
  try {
    const res = await fetch("/api/train/download-base", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base_id: baseId }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const ln of lines) {
        if (!ln.trim()) continue;
        const ev = JSON.parse(ln);
        if (ev.type === "progress") {
          el.trainBaseDownloadInfo.textContent = `${ev.percent}% · ${ev.detail}`;
        } else if (ev.type === "done") {
          el.trainBaseDownloadInfo.textContent = `Ready (${ev.size_gb} GB offline)!`;
          refreshTrainState();
        } else if (ev.type === "error") {
          throw new Error(ev.error);
        }
      }
    }
  } catch (err) {
    el.trainBaseDownloadInfo.textContent = `Error: ${err.message}`;
  } finally {
    el.trainDownloadBaseBtn.disabled = false;
  }
});

el.trainStartLoraBtn?.addEventListener("click", async () => {
  if (state.trainingActive) return;
  state.trainingActive = true;
  state.trainLossPoints = [];
  state.trainAbortController = new AbortController();
  el.trainStartLoraBtn.disabled = true;
  el.trainCancelBtn?.classList.remove("hidden");
  el.trainLivePanel?.classList.remove("hidden");
  renderTrainLossChart([]);
  el.trainLivePercent.textContent = "2%";
  el.trainProgressFill.style.width = "2%";
  el.trainLiveStage.textContent = "Starting PyTorch CUDA LoRA Trainer…";
  el.trainLiveDetail.textContent = "Freeing GPU VRAM & initializing dataset…";

  try {
    const rank = parseInt(el.trainRankSelect?.value || "8", 10);
    const res = await fetch("/api/train/start-lora", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.trainAbortController.signal,
      body: JSON.stringify({
        run_name: el.trainRunNameInput?.value.trim() || "my_custom_style",
        base_id: el.trainBaseSelect?.value || "qwen2.5-1.5b",
        algorithm: el.trainAlgoSelect?.value || "sft",
        epochs: parseInt(el.trainEpochsInput?.value || "3", 10),
        learning_rate: parseFloat(el.trainLrSelect?.value || "0.0002"),
        lora_r: rank,
        lora_alpha: rank * 2,
        max_seq_len: parseInt(el.trainSeqSelect?.value || "768", 10),
      }),
    });
    if (!res.ok) {
      const ej = await res.json().catch(() => ({}));
      throw new Error(ej.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const ln of lines) {
        if (!ln.trim()) continue;
        const ev = JSON.parse(ln);
        if (ev.type === "progress") {
          const pct = ev.percent ?? 10;
          el.trainLivePercent.textContent = `${pct}%`;
          el.trainProgressFill.style.width = `${pct}%`;
          el.trainLiveStage.textContent = ev.stage || "Training…";
          el.trainLiveDetail.textContent = ev.detail || "";
        } else if (ev.type === "metric") {
          el.trainLivePercent.textContent = `${ev.percent}%`;
          el.trainProgressFill.style.width = `${ev.percent}%`;
          el.trainLiveStage.textContent = `Training LoRA (${el.trainAlgoSelect?.value?.toUpperCase() || "SFT"})`;
          el.trainLiveDetail.textContent = ev.detail || "";
          el.trainTechEpoch.textContent = `${ev.epoch}/${ev.total_epochs}`;
          el.trainTechStep.textContent = `${ev.step}/${ev.total_steps}`;
          el.trainTechLoss.textContent = Number(ev.loss).toFixed(4);
          el.trainTechTps.textContent = `${ev.tok_per_sec} tok/s`;
          el.trainTechVram.textContent = `${ev.vram_gb} GB`;
          el.trainTechEta.textContent = `${ev.eta_sec}s`;
          el.trainChartLossLabel.textContent = `Loss: ${Number(ev.loss).toFixed(4)}`;
          state.trainLossPoints.push({ step: ev.step, loss: ev.loss });
          renderTrainLossChart(state.trainLossPoints);
        } else if (ev.type === "done") {
          el.trainLivePercent.textContent = "100%";
          el.trainProgressFill.style.width = "100%";
          el.trainLiveStage.textContent = "Training Complete · .gguf LoRA Ready!";
          el.trainLiveDetail.textContent = `${ev.adapter?.filename} (${ev.adapter?.size_mb} MB) · Final Loss ${ev.adapter?.final_loss}`;
          showTrainFeedback(`Trained ${ev.adapter?.filename} in ${ev.adapter?.elapsed_sec}s! Click "Activate in Chat" below to use it.`);
          refreshTrainState();
        } else if (ev.type === "error") {
          throw new Error(ev.error);
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      el.trainLiveStage.textContent = "Training Cancelled";
    } else {
      showTrainFeedback(`Training Failed: ${err.message}`, true);
    }
  } finally {
    state.trainingActive = false;
    state.trainAbortController = null;
    el.trainStartLoraBtn.disabled = false;
    el.trainCancelBtn?.classList.add("hidden");
  }
});

el.trainCancelBtn?.addEventListener("click", async () => {
  state.trainAbortController?.abort();
  await fetch("/api/train/cancel", { method: "POST" }).catch(() => {});
});

el.trainEvalBtn?.addEventListener("click", async () => {
  const prompt = el.trainEvalPromptInput?.value.trim() || "";
  if (!prompt) return;
  el.trainEvalBtn.disabled = true;
  el.trainEvalGrid?.classList.remove("hidden");
  el.trainEvalBaseOut.textContent = "Running Untrained Base Model…";
  el.trainEvalTrainedOut.textContent = "Running Trained AI…";
  try {
    const res = await fetch("/api/train/eval-compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        model: el.trainEvalModelSelect?.value || el.modelSelect?.value || "",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Evaluation failed.");
    el.trainEvalBaseOut.textContent = data.base_answer || "(empty)";
    el.trainEvalTrainedOut.textContent = data.trained_answer || "(empty)";
  } catch (err) {
    el.trainEvalTrainedOut.textContent = `Error: ${err.message}`;
  } finally {
    el.trainEvalBtn.disabled = false;
  }
});
