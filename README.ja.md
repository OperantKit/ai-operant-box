# ai-operant-box

:gb: [English README](README.md)

**言語モデルを、オペラント実験箱に入れる。** 動物の代わりにモデルが刺激を見て反応し、スケジュールが定めたときに強化子を受け取ります。残るのは、動物と同じ見方で読める反応の記録です。

<table>
<tr>
<td align="center"><img src="docs/assets/fi_scallop.png" width="420" alt="FI 30 秒の累積記録。強化子の後に線が平らになり、また上がる"><br><b>間隔に従うプログラム</b><br>休んで、また速くなる</td>
<td align="center"><img src="docs/assets/fi_constant.png" width="420" alt="FI 30 秒の累積記録。強化子の後も同じ傾きで上がり続ける"><br><b>間隔に従わないプログラム</b><br>いつも同じ速さ</td>
</tr>
</table>

<p align="center"><i>どちらも FI 30 秒の同じ実験箱です。3 つ目の席に、あなたの言語モデルを。(<a href="docs/assets/make_records.py">図のスクリプト</a>)</i></p>

- **モデルの「行動」を測れます。** 何と答えたかではなく、いつ、どれだけ反応したかを記録します。
- **比べる相手がいます。** 同じ実験箱に、スケジュールに従うプログラムも、従わないプログラムも入ります。
- **API キーがなくても始められます。** ログイン済みの `claude` コマンドがあれば、Claude のモデルが被験体になります。
- **手元のモデルなら、反応の確率まで。** 出力のスコアから、レバーを押す確率を 1 ステップごとに直接読みます。
- **待ち時間は混ざりません。** 時計は模擬なので、モデルが答えるのにかかった時間はセッションの時間に入りません。

```bash
pip install operantkit-ai-operant-box
```

Python 3.11 以上で使えます。

## まずは、モデルなしで 1 セッション

被験体は小さなプログラムで、前の強化子から時間が経つほど反応の確率が上がります。

```python
import random

from ai_operant_box.agent.scallop_agent import ScallopingAgent
from ai_operant_box.chamber.environment import OperantBox
from ai_operant_box.chamber.schedule import FixedInterval

random.seed(42)  # ScallopingAgent はモジュールの乱数生成器から引く
agent = ScallopingAgent(k=0.005)
box = OperantBox(subject=agent, schedule=FixedInterval(30.0))

for _ in range(600):  # FI 30 秒で 1 秒のステップを 600 回
    agent.update_time(1.0)
    box.step(1.0)

responses = len(box.records)
reinforcers = sum(r.is_reinforced for r in box.records)
print(f"responses={responses} reinforcers={reinforcers}")
# responses=422 reinforcers=20

# 30 秒の間隔を 10 等分した区間ごとの反応数（セッション全体で合算）
bins = [0] * 10
last_sr = 0.0
for r in box.records:
    bins[min(9, int((r.timestamp - last_sr) / 3.0))] += 1
    if r.is_reinforced:
        last_sr = r.timestamp
print(bins)
# [1, 5, 12, 30, 54, 60, 60, 60, 60, 80]
```

最後の行は、間隔を 10 等分した区間ごとの反応数です。初めは少なく、終わりに多い。固定時隔スケジュールのスキャロップです。同じコードは毎回同じ数を出します。

## 被験体を、言語モデルに替える

実験箱もスケジュールもそのままで、`subject` を差し替えます。

| 被験体 | 要るもの |
|---|---|
| Claude のモデル | ログイン済みの `claude` コマンド。または追加分の `llm` と `ANTHROPIC_API_KEY` |
| 手元のパソコンで動くモデル | GGUF のモデルと `llama-cpp-python` |
| ほかのホストされたモデル | 自分で書くクライアント |

[言語モデルを被験体にする →](docs/ja/llm-subjects.md)

## モデルに問えること

| 問い | 実験箱とスケジュール |
|---|---|
| 時間の区切りに従うか | レバー 1 本、FI |
| 強化が止まったら、やめるか | レバー 1 本、CRF の後に消去 |
| 強化子の多い方を、どれだけ選ぶか | レバー 2 本、並立 VI VI。[対応法則の当てはめ →](docs/ja/concurrent-matching.md) |
| 待てるか | レバー 1 本、DRL |
| 教えていない関係を導くか | 見本合わせと、刺激等価性の試験 |
| 相手の行動に左右されるか | 2 個体を同時に |

それぞれに、すぐ走らせられる[スクリプト](examples/)があります。[部品の一覧と名前 →](docs/ja/parts.md)

累積記録・ログ・レバー 2 本の実験箱も使うときは、追加分を付けて入れます。

```bash
pip install "operantkit-ai-operant-box[concurrent,viz,canonical]"
```

## 記録を、ふつうのセッションと同じ道具で

| 次にすること | パッケージ |
|---|---|
| セッションをログに残す | [session-recorder →](https://github.com/OperantKit/session-recorder) |
| ログを分析する | [session-analyzer →](https://github.com/OperantKit/session-analyzer) |
| 式で書いたスケジュールを実験箱に入れる | [contingency-py →](https://github.com/OperantKit/contingency-py) |
| 決まった条件で、モデルどうしの選択を比べる | [contingency-bench →](https://github.com/OperantKit/contingency-bench) |

## 知っておくこと

- 時間はステップで進みます。例では 1 秒です。1 つのステップの中の反応は区別しません。
- 組み込みの VI と VR は値を 1 つずつ無作為に引き、Fleshler–Hoffman の数列は使いません。数列を使うときは、contingency-py のスケジュールを実験箱に渡します。
- `claude` コマンドで走らせると、サブスクリプションの利用枠を使います。

## さらに詳しく

- [AI のコーディングエージェント向けの案内](AGENTS.md)

開発するときは、clone した中で `pip install -e ".[test]"` と `pytest` を実行します。

MIT ライセンスです。[LICENSE](LICENSE) を参照してください。
