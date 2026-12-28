# 引き継ぎメモ

前の会話を見なくても続きができるようにするためのメモです。やり取りは日本語で行います。

## 現在の状態(2026-12-28)
| リポジトリ | ブランチ | 元にした公式版 | プルリクエスト(フォーク内、下書き) |
|---|---|---|---|
| `ysk-ut-git/sd-webui-forge-classic` | `my-fixes` | `neo` の `ac73c77` | #1 |
| `ysk-ut-git/adetailer-neo` | `my-fixes` | `main` の `af228eb` | #1 |

- 公式(`Haoming02/...`)には何も送っていません。
- 利用者のPCへの導入は、**まだ完了の報告がありません**。手順は `INSTALL.md` にあります。
- 両リポジトリに自動テスト(CI)はありません。

## 依頼の経緯
1. Forge Neoの不具合と仕様のずれの修正、最適化
2. 旧ForgeでHires. fixとADetailerを併用すると遅い件が、Neoで直っているかの確認
3. 「100%の後にもう一度Hires. fixが動くように見える」件の調査と表示の修正
4. 高速化の提案と実装(Hires. fixとADetailerの組み合わせを含む)
5. フォークでの公開と、導入手順の文書化
6. Python 3.14への対応
7. 読み込みから出力までの最適化と不具合の修正、ボトルネックの調査(`PERFORMANCE.md`)

## 分かったこと
- Hires. fixは1枚の生成につき1回で、旧ForgeでもNeoでも余計には走りません。
- 100%の後に動くのはADetailerの顔の描き直しと考えられます。検出後に工程数を足していたため、進捗が戻っていました。利用者の画面やログでは未確認です。
- 旧ForgeはHires. fixのたびに拡張機能の準備処理を2回呼びます。Neoは1回です。
- 「Hires steps」が0だと、1回目と同じステップ数を拡大後の解像度で全部実行します。
- ADetailer-Neoは初期設定(Strict)で、顔1つを約1メガピクセルで描き直します。

## 変更の要点
**ADetailer-Neo**
- `lib_adetailer/progress.py`: 1画像×1タブごとに進捗の枠を先に確保し、顔の数が分かったら枠を分割します。
- `lib_adetailer/cond_reuse.py`: プロンプトの読み込み結果を使い回します。SDXLは解像度の情報だけを差し替えます。入力画像に依存するモデル(Kontextなど)と未知のモデルは対象外です。
- `lib_adetailer/detection/ultralytics.py`: YOLOを読み込んだまま使います(`-world` は除く)。
- 新しい設定 `ad_max_megapixels` と `ad_skip_large_region`。初期値0はオフです。

**Forge Neo**
- Spectrumが、Hires. fixとimg2imgで実際のステップ数を使うようにしました。
- そのほかの修正は、コミット「Fix assorted bugs ...」とプルリクエスト#1の説明にあります。

## Python 3.14への対応(2026-12-28)
3.13での導入手順と部品の版は変えていません。推奨は引き続き3.13です。

| 問題(3.14だけで起きる) | 対応 |
|---|---|
| `pydantic-core 2.27.2` と `scikit-image 0.25.2` に3.14用のホイールがなく、導入が止まる | `requirements.txt` で、3.14以上だけ新しい版を指定 |
| `gradio 4.40` が `pillow<11` を求め、導入が止まる | 依存部品を `requirements-gradio-py314.txt` から入れ、gradio本体は `--no-deps` で入れる |
| `requirements_met` がPythonの版の条件を読まない | 条件に合わない行を飛ばす |
| `shared.sd_model` が2回目の読み出しから `None` になり、生成できない。`batch_cond_uncond` の設定も無視される | `shared.py` から同名の初期値を消した。3.14はモジュールのプロパティより、同名の値を優先して読むことがある。**ここに値を代入し直さない** |
| 新しいpydanticのスキーマをgradioが読めず、トップページが500になる | `gradio_extensions.py` で真偽値のスキーマを `Any` として扱う |

- 確認: 3.14.6(Linux)で、導入処理、テスト、画面とAPIの起動、Generateボタン、YOLO、MediaPipe。torchの版をそろえると、模擬画像19条件が3.13と一致。ADetailer-Neoは変更不要。
- Windowsは、必要なホイールが揃うことだけを確認。実機での導入と起動は未確認。
- 未確認: `--xformers`、`--sage`、`--flash`、`--nunchaku` の部品、ほかの拡張機能、3.14のフリースレッド版。
- `asyncio` のイベントループ設定は3.14では動くが、Python 3.16で削除される予定。
- torchを2.16に上げると、`torch.jit.script` がなくなり、TEEDとZoeの前処理が動かない(Pythonの版とは無関係)。今の指定は2.15。

## 読み込みから出力までの修正(2026-12-28)
乱数の重みを入れたSD1.5形式のモデルで本物の処理を通し、再現したものを直しました。速さの調査は `PERFORMANCE.md` にあります。

| 段階 | 不具合 | 修正 |
|---|---|---|
| 読み込み | 無視するキーの接頭辞(`"lm_head."` など)が1文字ずつに分解され、テキストモデルの重みの欠落が報告されない | `state_dict.py` で1つの接頭辞として扱う |
| 読み込み | 同じ名前の、より古い日付のファイルに置き換えると、前のハッシュと情報が使われる | 日付が違えば計算し直す |
| サンプリング | 1ステップ目が終わる前に中断すると `NoneType` のエラーになるか、前の処理の大きさの違う画像が使われる | 開始時の潜在画像を返す |
| サンプリング | 乱数が「NV」のとき、マスク部分のノイズにシードが効かず、同じシードで画像が変わる(最大187階調) | 「NV」でもPyTorchの乱数にシードを設定 |
| サンプリング | 「Ignore Negative Prompt during Early Steps」が最初のステップに効かない | 先頭から、指定した割合だけ効かせる |
| サンプリング | ControlNetのモデル一覧が、サンプリングのたびに増える | 元の一覧を書き換えない |
| VAE | img2imgのエンコードに使う乱数にシードがなく、同じシードでもわずかに変わる | 固定した乱数を使う |
| VAE | `VAE.clone()` が縮小率などを写さず、タイル処理で落ちる(本体では未使用。拡張機能向け) | すべて写す |
| 出力 | 生成情報のない画像に `parameters: None` と書き込む(元画像の保存など) | 書き込まない |
| 出力 | 設定で常に付けるLoRAの表記が、Hires. fixで二重に記録される(コードを読んで修正。再現テストなし) | 1回だけ付ける |

- 修正前後の比較(CPU、128px、10条件): txt2img系、Hires. fix(Latent)、「Only masked」のinpaintの7条件は完全一致。img2img、inpaint(全体)、Hires. fix(Lanczos)の3条件は、エンコードの乱数を固定したため変わる。img2imgで測った差は最大1階調で、修正前も同じシードの実行ごとに1階調ずれていた。
- 検証用モデルはエンコードの乱数をほぼ0にしてある。実際のモデルでは、差がこれより大きい可能性がある。
- LoRAあり(350層)でも、画像とUNetの重みが一致。ADetailerの模擬19条件も一致。
- 3.14で、サーバーを起動してAPIからtxt2img、Hires. fix、img2imgを実行し、保存まで確認。

## ADetailerの枠とマスクのずれ(2026-12-28に修正)
公式版からある不具合。マスクだけを間引き、検出枠を残していたため、残りの顔に別の顔の縦横比とデノイズの強さが使われていた。枠とマスクを組で扱うように直した(`adetailer-neo` の `mask.py`、`mediapipe.py`、`scripts/adetailer.py`)。

- 「Merge」は、すべての顔を囲む枠を使う。
- 「Merge and Invert」は、背景の枠を使う。枠が画像全体になり、顔の大きさに応じたデノイズの調整では強さが0になるか、負の指数で割り算のエラーになるため、調整をかけない。
- MediaPipeのメッシュで画像の外に出た顔は、マスクも除く(コードを読んで修正。再現テストなし)。
- 確認: `adetailer_bbox.py` の13項目が3.13と3.14で成功(修正前は9項目が不一致)。`adetailer_sim.py` の19条件は、修正前後で画像が一致。

## 未確認・未調査
- GPUと学習済みモデルでの画像、生成時間、VRAM使用量
- ControlNetを併用したADetailer(コードを読んだだけ)
- VRAMが足りないときの部分的な読み込み(コードを読んだだけ)、SDXL以降の新しいモデルの処理、画面側のJavaScript
- `INSTALL.md` の計算量は、画素数×ステップ数からの試算です。実測時間ではありません。

## テスト
GPUもモデルも不要です。Forge Neoの `requirements.txt`、PyTorch、`pytest`、`gradio_rangeslider`、`huggingface_hub`、`rich`、`pydantic` が必要です。`yolo_reuse.py` には `ultralytics==8.3.253` も要ります。
`AD` にはADetailer-Neoのフォルダを絶対パスで指定します。リポジトリの一番上で実行します。

```
python -m pytest dev-notes/tests/test_forge_neo_fixes.py
python dev-notes/tests/spectrum_steps.py
python dev-notes/tests/compile_graph.py
AD=/path/adetailer-neo python dev-notes/tests/yolo_reuse.py
AD=/path/adetailer-neo MODEL=sd15 python dev-notes/tests/adetailer_grid.py
AD=/path/adetailer-neo python dev-notes/tests/adetailer_bbox.py

# 修正前後の比較(MODELはxl、sd15、other)
AD=/path/修正前 MODEL=xl python dev-notes/tests/adetailer_sim.py > before.txt 2>&1
AD=/path/修正後 MODEL=xl python dev-notes/tests/adetailer_sim.py > after.txt 2>&1
python dev-notes/tests/compare.py before.txt after.txt
```

`make_random_checkpoint.py` と `pipeline.py` の使い方は `PERFORMANCE.md` にあります。

最後の結果: 3.13と3.14で70件成功(修正前のコードでは、今回追加した分のうち12件が失敗)。SDXLの15条件で画像と生成情報が一致し、進捗の逆戻りは15条件から0に、テキストモデルの読み込みは161回から46回に減りました。

## 利用者の環境と、実測を読むときの目安(2026-12-28)
- 環境: RTX 3090(24GB)、主にSDXL系の wai-illustrious。
- 設定: 1024x1024を25〜30ステップ、Hires. fixで2048x2048を10〜15ステップ。
- アップスケーラー、ADetailerの有無と顔の数、LoRAの数、CFGの値、実測時間は未回答。

次は計算値で、実測ではない(CFGあり、実効性能を、公開ベンチから換算した約43 TFLOP/秒と仮定。演算量は `PERFORMANCE.md`)。初めの版の「下限」は、3090のTensorコアを数えない誤った値だったので差し替えた。これは目安で、下限ではない。

| 処理 | 1ステップの目安 | 合計の目安 |
|---|---|---|
| 1024px、25〜30ステップ | 約0.31秒 | 約8〜9.5秒 |
| 2048px、10〜15ステップ | 約1.7秒 | 約17〜25秒 |
| 2048pxのVAE復号 | − | 約1.1秒 |

- UNetの演算の約64〜76%がHires. fix。CPUの命令発行は律速にならない見込み。
- 1ステップの時間は、2048pxが1024pxの約5.3倍なら計算どおり。大幅に長ければ、VRAM不足(ログの `loaded partially`)か実装側の問題を調べる。
- Hires stepsはすでに10〜15なので、`INSTALL.md` の5の1番目は実施済みに近い。次の候補は、倍率を1.5倍に(Hires部分の演算が約52%減)、Hires stepsを15から10に(約33%減)、Spectrum、ADetailerの解像度の上限。どれも画像が変わる。
- 次に試すのは `--fast-fp16 --autotune`(手順は `INSTALL.md` の5、根拠は `PERFORMANCE.md` の「理論と実用の差」)。3090のSDXLで時間が約20%減った報告がある。画像は変わる。利用者の結果はまだない。
- 標準の3090は、SDXLの生成全体で約49 TFLOP/秒という別の公開値もある。上の目安は約43で計算しているので、実測が1〜2割短くても不思議はない。

## 次にすること
1. 利用者の実測を待つ。必要な情報は、導入方法、修正前後の生成時間(起動後2枚目)、1枚分のコンソールログ、上の未回答の設定。
2. 同じシードで画像が変わった場合は、まず「変わる条件」(`INSTALL.md` の4)に当たるかを見る。
3. 問題がなければ、`my-fixes` を各フォークの既定ブランチに取り込むかを利用者に確認する。
4. 公式へ提案する場合は、バグ修正だけを機能ごとに分け、`dev-notes/` は含めない。ADetailer-Neoは機能要望を受け付けていない。
