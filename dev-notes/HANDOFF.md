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

## 未確認・未調査
- GPUと実際のモデルでの画像、生成時間、VRAM使用量
- ControlNetを併用したADetailer、MediaPipeの検出器
- Neoのメモリ管理とLoRAのコードの一部、画面側のJavaScript
- `INSTALL.md` の計算量は、画素数×ステップ数からの試算です。実測時間ではありません。

## テスト
GPUもモデルも不要です。Forge Neoの `requirements.txt`、PyTorch、`pytest`、`gradio_rangeslider`、`huggingface_hub`、`rich`、`pydantic` が必要です。`yolo_reuse.py` には `ultralytics==8.3.253` も要ります。
`AD` にはADetailer-Neoのフォルダを絶対パスで指定します。リポジトリの一番上で実行します。

```
python -m pytest dev-notes/tests/test_forge_neo_fixes.py
python dev-notes/tests/spectrum_steps.py
AD=/path/adetailer-neo python dev-notes/tests/yolo_reuse.py
AD=/path/adetailer-neo MODEL=sd15 python dev-notes/tests/adetailer_grid.py

# 修正前後の比較(MODELはxl、sd15、other)
AD=/path/修正前 MODEL=xl python dev-notes/tests/adetailer_sim.py > before.txt 2>&1
AD=/path/修正後 MODEL=xl python dev-notes/tests/adetailer_sim.py > after.txt 2>&1
python dev-notes/tests/compare.py before.txt after.txt
```

最後の結果: 49件成功。SDXLの15条件で画像と生成情報が一致し、進捗の逆戻りは15条件から0に、テキストモデルの読み込みは161回から46回に減りました。

## 次にすること
1. 利用者の導入結果を聞く。必要な情報は、GPUの機種、モデル、導入方法、修正前後の生成時間、1枚分のコンソールログ。
2. 同じシードで画像が変わった場合は、まず「変わる条件」(`INSTALL.md` の4)に当たるかを見る。
3. 問題がなければ、`my-fixes` を各フォークの既定ブランチに取り込むかを利用者に確認する。
4. 公式へ提案する場合は、バグ修正だけを機能ごとに分け、`dev-notes/` は含めない。ADetailer-Neoは機能要望を受け付けていない。
