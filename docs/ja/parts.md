# パッケージの部品

:gb: [English](../en/parts.md)

| 部品 | 中身 |
|---|---|
| 被験体 (`ai_operant_box.agent`) | `Subject` の I/F (`sense(SD)`、`act() -> R`、`learn(SR)`)。数値エージェント (`ScallopingAgent`、`BernoulliAgent`、Baum & Grace, 2020 に基づく `InductionAgent`、`MatchingAgent`)。Anthropic API・`claude` コマンド・手元の GGUF モデルを通した LLM の被験体 |
| 実験箱 (`ai_operant_box.chamber`) | `OperantBox` (レバー 1 本。contingency-py のスケジュールも受け、`Overlay` などの outcome の罰を読み分ける)、`ConcurrentBox` (レバー 2 本。contingency-py を使った切り替え遅延付きの並立 VI VI)、`LeaderFollowerBox` (相互依存スケジュールの下の 2 個体。Benvenuti et al., 2024)、`MatchingToSampleBox` (会話の 1 往復が 1 試行。contingency-py の `MatchingToSample` を使う) |
| スケジュール | CRF、EXT、FI、DRL、VI、VR、RI、RR、2 個体の相互依存スケジュール |
| 解析 (`ai_operant_box.analytics`) | 累積記録、FI スキャロップの当てはめ `P(R \| t) = min(1, k * t**2)`、FI のパタンの指標 (quarter life、曲率指数)、一般化マッチング法則の当てはめ |
| OKL への出力 | `async_simulator.canonical_sink.mirror_events_to_sink` がイベントを [session-recorder](https://github.com/OperantKit/session-recorder) の書き出し先に渡す |
| 例 (`examples/`) | Claude の被験体で CRF、CRF の後の消去、FI、DRL、罰の有無を切り替える VI、並立 VI VI、ヨークト強化、2 個体のスケジュール、刺激等価性の試験 (Sidman & Tailby, 1982)。数値の被験体で並立 VI VI。Q 学習の被験体と Claude の被験体で並立連鎖 (Fantino, 1969)、遅延低減の予測値つき。手元のモデルで FI |

## 制限

- **時間は離散的なステップで進みます。** ふつうは 1 秒で、1 ステップの中の反応は区別しません。
- **変動スケジュールは Fleshler–Hoffman ではありません。** 単一レバーの実験箱の VI・VR・RI・RR の値は、指数分布から独立に引いて整数に丸めたものです。2 本レバーの実験箱は contingency-py のスケジュールを使い、`OperantBox` にも contingency-py のスケジュールを渡せます。
- **被験体はモデルで、生体ではありません。** 数値エージェントは実験箱と指標を確かめるためのものです。`LLMSubject` はモデルの返事全体を行動とみなすので、返事が行動名そのものであるときだけ数えられます。`StreamingLLMSubject` は返事の中から行動名を探し、行動名が 1 つに定まらない返事を「Nothing」として記録します。
- **ホストされた LLM の被験体は Claude のモデルだけ**です (Anthropic API か `claude` コマンド)。他のモデルには自作のクライアントが要ります。
- **`operantkit-aibox` コマンドは短い動作確認 (`operantkit-aibox smoke`。同じ引数なら毎回同じ行を出し、`--seed` で別の乱数列にする) しかしません。** 実験は Python か `examples/` のスクリプトから走らせます。

## 試験

テストに anthropic SDK と `claude` コマンドは要りません。手元のモデルを読み込むテスト 1 つだけは、`llama-cpp-python` が入っていて `AOB_GGUF` が GGUF ファイルを指すとき以外はスキップされます。Rust のエンジンを確かめるテスト 1 つは、`contingency_core` が入っているとき以外はスキップされます（contingency-py と一緒に入ります）。`tests/test_readme_examples.py` は両方の README の Python の例を走らせ、出力された行を照合します。

## 参考文献

- Baum, W. M., & Grace, R. C. (2020). Matching theory and induction explain operant performance. *Journal of the Experimental Analysis of Behavior, 113*(2), 390–418. https://doi.org/10.1002/jeab.583
- Benvenuti, M. F., Bernardy, J. L., de Toledo, T. F. N., Santiago, J., Siqueira, J. de O., & Silveira, P. S. P. (2024). The role of schedules of reinforcement in the experimental analysis of social behavior. *Perspectives on Behavior Science, 47*(4), 717–738. https://doi.org/10.1007/s40614-024-00421-5
- Fantino, E. (1969). Choice and rate of reinforcement. *Journal of the Experimental Analysis of Behavior, 12*(5), 723–730. https://doi.org/10.1901/jeab.1969.12-723
- Sidman, M., & Tailby, W. (1982). Conditional discrimination vs. matching to sample: An expansion of the testing paradigm. *Journal of the Experimental Analysis of Behavior, 37*(1), 5-22. https://doi.org/10.1901/jeab.1982.37-5
