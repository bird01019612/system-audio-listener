# system-audio-listener

讓 AI「聽得到」電腦正在播放的聲音。這是一個 [Claude](https://claude.ai) skill，也可以當一般的命令列工具使用。

它會錄下電腦輸出裝置正在播放的聲音（喇叭／耳機的 loopback：影片、線上會議、直播、音樂、遊戲……任何程式），接著：

- 用本機的 Whisper 模型（[faster-whisper](https://github.com/SYSTRAN/faster-whisper)）把語音轉成**有時間戳的逐字稿**，自動偵測語言，聽到什麼語言就寫成什麼語言
- 量測音量、安靜比例、各頻段能量，判斷「到底有沒有聲音」
- 需要時輸出頻譜圖（spectrogram），讓 AI 也能「看」音樂或雜音

所有錄音與辨識都在你的電腦上完成，不會上傳到任何地方。

*English: a Claude skill / CLI that records what your computer is playing (speaker loopback) and returns a local Whisper transcript in the spoken language, loudness and spectrum facts, and an optional spectrogram. Everything runs locally.*

## 安裝

需要 [uv](https://docs.astral.sh/uv/)（會自動準備 Python 3.12 與套件）。

**Claude Code**（個人 skill）：

```bash
git clone https://github.com/bird01019612/system-audio-listener.git ~/.claude/skills/system-audio-listener
```

Windows PowerShell：

```powershell
git clone https://github.com/bird01019612/system-audio-listener.git "$HOME\.claude\skills\system-audio-listener"
```

之後直接跟 Claude 說「幫我聽一下現在電腦在播什麼」、「把這段會議講的重點記下來」之類的話就會用到它。要更新：在該資料夾執行 `git pull`。

**Claude 應用程式**：把這個資料夾壓成 zip（或 `.skill`）後，在 Claude 的 Skills 設定頁上傳。注意：錄音必須在你自己的電腦上執行，雲端環境沒有你的音效卡。

## 直接當命令列工具使用

```bash
uv run scripts/listen.py devices                          # 列出輸出裝置與麥克風
uv run scripts/listen.py listen --seconds 20              # 錄 20 秒預設喇叭的聲音並轉文字
uv run scripts/listen.py listen --device HDMI --seconds 30 --spectrogram
uv run scripts/listen.py listen --seconds 60 --stop-on-silence 2   # 聲音結束 2 秒後自動停止
uv run scripts/listen.py transcribe meeting.mp4           # 轉錄現有的影音檔
```

第一次執行會下載套件（約 200 MB）和 Whisper `small` 模型（約 0.5 GB），之後幾秒就能啟動。

常用選項：

| 選項 | 說明 |
|---|---|
| `--seconds N` | 錄音長度（搭配 `--stop-on-silence` 時為上限），預設 15 |
| `--stop-on-silence S` | 聽到聲音後，安靜 S 秒就停止 |
| `--device 名稱` | 輸出裝置名稱的一部分（見 `devices`），預設為系統預設裝置 |
| `--source mic` | 改錄麥克風 |
| `--language zh` | 強制語言（預設自動偵測） |
| `--multilingual` | 中英混雜時，每 30 秒重新偵測語言 |
| `--prompt "以下是繁體中文的句子。"` | 給 Whisper 的提示；這句可讓中文以繁體字輸出 |
| `--model base / large-v3-turbo` | 更快／更準（預設 `small`） |
| `--whisper-device cuda` | 使用 NVIDIA GPU（需安裝 CUDA 12 與 cuDNN 9） |
| `--spectrogram` | 另存頻譜圖 `spectrogram.png` |
| `--no-transcribe` | 只量測聲音，不做語音辨識 |
| `--json` | 以 JSON 輸出 |
| `--discard-audio` | 分析完刪除錄下的 WAV |

輸出會印在畫面上，並另存 `report.md`、`result.json`（UTF-8）到暫存資料夾（只保留最近 20 次）。

## 支援平台

- **Windows**：直接可用（WASAPI loopback）。
- **Linux**：PulseAudio 或 PipeWire（pipewire-pulse）。
- **macOS**：系統沒有內建 loopback，需先安裝 [BlackHole](https://github.com/ExistentialAudio/BlackHole) 等虛擬音訊裝置，把輸出導過去後用 `listen --source mic --device BlackHole`。

## 隱私

- 錄音只寫到本機暫存資料夾，語音辨識也在本機執行。
- 只有在你要求時才會錄麥克風。
- 請只在你有權錄製的內容上使用（例如會議前先取得與會者同意）。

## 授權

MIT
