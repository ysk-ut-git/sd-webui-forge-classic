# 修正版の導入手順(Windows・初心者向け)

Forge NeoとADetailer-Neoの修正版に切り替える手順です。モデル、生成画像、設定はそのまま残り、いつでも元に戻せます。

> 修正版はCPU上の模擬テストだけで確認しています。GPUでの実際の生成は、この手順で初めて試すことになります。

## 1. 準備
1. いまの状態で1枚生成し、**シード、設定、生成時間**を控えます(あとで比べます)。
2. Forge Neoを終了します。黒い画面も閉じます。

## 2. Forge Neo本体を切り替える
1. `webui-user.bat` があるフォルダを開きます。
2. フォルダ上部のアドレス欄に `cmd` と入力し、Enterを押します。
3. 開いた黒い画面で、1行ずつ実行します。

```
git status
git remote add myfork https://github.com/ysk-ut-git/sd-webui-forge-classic
git fetch myfork
git switch -c my-fixes --track myfork/my-fixes
```

`git status` で `not a git repository` と出たら、「6. ZIPで入れた場合」へ進みます。

## 3. ADetailerを切り替える
1. Forge Neoの `extensions` フォルダの中にある、ADetailerのフォルダを開きます。
2. 同じように `cmd` を開き、`git remote -v` を実行します。

**`Haoming02/ADetailer-Neo` と表示された場合**

```
git remote add myfork https://github.com/ysk-ut-git/adetailer-neo
git fetch myfork
git switch -c my-fixes --track myfork/my-fixes
```

**違う名前が表示された場合、またはADetailerがない場合**

1. 古いADetailerのフォルダを、`extensions` の外(デスクトップなど)へ移します。削除はしません。
2. `extensions` フォルダで `cmd` を開き、次を実行します。

```
git clone -b my-fixes https://github.com/ysk-ut-git/adetailer-neo ADetailer-Neo
```

別の版の設定値が残っていると、うまく動かないことがあります。その場合は設定画面のADetailerの項目を見直します。

## 4. 確認
1. 両方のフォルダで `git status` を実行し、`On branch my-fixes` と出ることを確かめます。
2. `webui-user.bat` で起動します。
3. 控えたシードと設定で1枚生成し、次を確かめます。
   - 前と同じ画像になる
   - 進捗に「Inpainting 1/3」のように表示され、100%から戻らない

次の場合は、同じシードでも画像が変わります(不具合の修正によるもの)。
- サンプラーがDPM++ 2s a RFかKohaku LoNyu Yogで、`[A:B:0.5]` のようなプロンプト編集を使う
- VAEの縮小率が8倍でないモデルで、シードのリサイズを使う
- Hires. fixやimg2imgでSpectrumを使う
- Settingsの「Ignore Negative Prompt during Early Steps」を0以外にしている
- ADetailerで複数の顔を検出し、「Mask: Dilation (+) / Erosion (-)」を負にするか、img2imgのマスクで一部の顔を除くか、「Merge」を使う
- ADetailerで「Merge and Invert」を使う
- 乱数の設定が「NV」で、inpaintかADetailerを使う(以前は毎回変わっていた)
- img2img、inpaint、ADetailer、Hires. fix(画像を拡大する方式)を使う。違いはごくわずかなはずだが、学習済みモデルでは未確認(以前も実行ごとにわずかに変わっていた)

## 5. さらに速くする設定
### 起動オプション(ステップ数や解像度はそのまま)
RTX 3090のSDXLで、1枚が5.47秒から4.35秒(約20%減)になった報告があります。1人がLinuxのComfyUIで測った値で、Forge NeoとWindowsでの効果は未確認です。同じシードでも画像が変わり、一部の細部は目で分かるほど変わることがあります。

1. 今の状態で、1024pxと、Hires. fixありの2通りを生成し、シード、時間、画像を控えます。時間は、起動後2枚目のものを使います。
2. `webui-user.bat` をメモ帳で開き、`set COMMANDLINE_ARGS=` の行の最後に、空白を1つあけて次を足します。すでに書いてあるものは消しません。

```
--fast-fp16 --autotune
```

3. 起動し、黒い画面に `allow_fp16_accumulation: True` と `benchmark: True` が出ることを確かめます。
4. 1と同じシードと設定で生成し、2枚目の時間と画像を比べます。解像度が変わった直後は調整が入り、遅くなることがあります。
5. 画質が気になるときは、足した2つを消せば元に戻ります。片方ずつ試すと、どちらの影響かが分かります。

さらに試すなら、生成画面の「Torch Compile Integrated」を `guard_filter_fn` にします(3090のSDXLで1.05倍の報告)。
- 解像度ごとに、最初の1回だけ長く待ちます。
- 戻すときは `Disable` を選びます。`Automatic` は「今の状態のまま」という意味です。
- 項目が出ないときは、部品の `triton` が入っていません。効果が小さいので、無理に入れる必要はありません。
- `--xformers`、`--sage`、`--flash` を使っていると、注意機構の部分には効きません。

### 計算量を減らす設定
どれも画像が変わります。**1つずつ変えて**、画質と時間を比べます。

| 順番 | 場所 | 変更 | 計算量の目安 |
|---|---|---|---|
| 1 | 生成画面のHires. fix | 「Hires steps」を0から12前後に | Hires部分が約60%減(1回目が30ステップの場合) |
| 2 | Settings → ADetailer | 「Maximum inpainting resolution in Megapixels」を0.5〜0.6に | 0.5で顔部分が約55%減 |
| 3 | Settings → ADetailer | 「Skip regions that would be enlarged by less than this ratio」を1.0〜1.2に | 飛ばした顔の分がゼロに |
| 4 | 生成画面のSpectrum Integrated | 有効にし、Settings → ADetailerの「Names of Script to apply to ADetailer」の末尾に `,spectrum` を追加 | 1回目 約37%減、Hires 約20%減、顔 約23%減 |

2は、ADetailerの「Use separate width/height」がオフのときだけ効きます。

## 6. ZIPで入れた場合
1. [git](https://git-scm.com/downloads) を入れます。
2. 置きたい場所で `cmd` を開き、次を実行します。

```
git clone -b my-fixes https://github.com/ysk-ut-git/sd-webui-forge-classic sd-webui-forge-neo-fixed
```

3. 新しいフォルダの `webui-user.bat` をメモ帳で開き、`set COMMANDLINE_ARGS=` の後ろに、元のモデルの場所を書きます。

```
set COMMANDLINE_ARGS=--model-ref "D:\元のフォルダ\models"
```

4. 「3. ADetailerを切り替える」の後半(`git clone`)を、新しいフォルダの `extensions` で実行します。
5. `webui-user.bat` で起動します。初回は部品を自動で入れるので時間がかかります。Pythonの準備は、このリポジトリの `README.md` の「Installation」を見ます。

## 7. 元に戻す
| フォルダ | 実行する行 |
|---|---|
| Forge Neo | `git switch neo` |
| ADetailer | `git switch main` |

古いADetailerを移した場合は、新しい `ADetailer-Neo` フォルダを `extensions` の外へ出し、古いフォルダを戻します。

## 8. あとから更新する
修正版が新しくなったら、両方のフォルダで `git pull` を実行します。公式の更新は自動では入りません。取り込むには、修正版との統合作業が必要です。

## Python 3.14を使う場合
Pythonは3.13を勧めます。いま3.13で動いているなら、変える必要はありません。3.14はLinuxで動作を確かめましたが、Windowsの実機では未確認です。

切り替えるときは、Forge Neoの `venv` フォルダの名前を `venv-313` に変えてから、3.14で `webui-user.bat` を起動します。部品は自動で入り直します。戻すときは、新しい `venv` を消し、`venv-313` を `venv` に戻します。

## 困ったとき
| 表示 | 対応 |
|---|---|
| `remote myfork already exists` | 追加済みです。次の行へ進みます |
| `a branch named 'my-fixes' already exists` | `git switch my-fixes` を実行します |
| `would be overwritten` | 自分で変更したファイルとぶつかっています。何も変わっていないので、そこで止めます |
| `git` が見つからない | [git](https://git-scm.com/downloads) を入れ、黒い画面を開き直します |
| それ以外 | 黒い画面の文字をそのまま保存し、相談します |

Stability Matrixで入れた場合は、使っている間はStability Matrix側の「更新」を押しません。修正版から切り替わることがあります。
