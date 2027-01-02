# Parts of the package

:jp: [日本語版](../ja/parts.md)

| Part | Contents |
|---|---|
| Subjects (`ai_operant_box.agent`) | The `Subject` interface (`sense(SD)`, `act() -> R`, `learn(SR)`); numerical agents (`ScallopingAgent`, `BernoulliAgent`, `InductionAgent` after Baum & Grace, 2020, `MatchingAgent`); LLM subjects through the Anthropic API, the `claude` command, or a local GGUF model |
| Chambers (`ai_operant_box.chamber`) | `OperantBox` (one lever; also takes a contingency-py schedule and reads punishers in its outcomes, e.g. `Overlay`), `ConcurrentBox` (two levers, concurrent VI VI with a changeover delay, using contingency-py), `LeaderFollowerBox` (two subjects on an interdependent schedule; Benvenuti et al., 2024), `MatchingToSampleBox` (one conversation turn per trial, on contingency-py's `MatchingToSample`) |
| Schedules | CRF, EXT, FI, DRL, VI, VR, RI, RR, and a dyadic interdependent schedule |
| Analytics (`ai_operant_box.analytics`) | Cumulative records, the FI scallop fit `P(R \| t) = min(1, k * t**2)`, FI pattern measures (quarter life, index of curvature), and the generalized matching law fit |
| OKL output | `async_simulator.canonical_sink.mirror_events_to_sink` passes the events to a [session-recorder](https://github.com/OperantKit/session-recorder) sink |
| Examples (`examples/`) | Claude subjects on CRF, CRF then extinction, FI, DRL, VI with and without punishment, concurrent VI VI, yoked reinforcement, a two-subject schedule, and a stimulus-equivalence test (Sidman & Tailby, 1982); numerical subjects on concurrent VI VI; a Q-learner and a Claude subject on concurrent chains (Fantino, 1969), next to the delay-reduction prediction; a local model on FI |

## Limitations

- **Time moves in discrete steps,** usually 1 s; responses within a step are not resolved.
- **Variable schedules are not Fleshler–Hoffman.** VI, VR, RI, and RR values in the single-lever chamber are independent draws from an exponential distribution, rounded to whole numbers. The two-lever chamber uses contingency-py's schedules, and `OperantBox` takes one too.
- **The subjects are models, not organisms.** The numerical agents exist to check the chamber and the measures. `LLMSubject` takes the model's whole reply as the action, so only a reply that is exactly an action name counts; `StreamingLLMSubject` looks for an action name in the reply and records a reply that names no single action as "Nothing".
- **Hosted LLM subjects are Claude models** (the Anthropic API or the `claude` command). Other models need your own client.
- **The `operantkit-aibox` command only runs a short smoke test** (`operantkit-aibox smoke`, which prints the same line on every run for the same arguments; `--seed` picks another stream); experiments are run from Python or the scripts in `examples/`.

## Tests

The anthropic SDK and the `claude` command are not needed for the tests; the one test that loads a local model is skipped unless `llama-cpp-python` is installed and `AOB_GGUF` names a GGUF file, and the one test that checks the Rust engine is skipped unless `contingency_core` is installed (it comes with contingency-py). `tests/test_readme_examples.py` runs the example in both READMEs and checks the printed lines.

## References

- Baum, W. M., & Grace, R. C. (2020). Matching theory and induction explain operant performance. *Journal of the Experimental Analysis of Behavior, 113*(2), 390–418. https://doi.org/10.1002/jeab.583
- Benvenuti, M. F., Bernardy, J. L., de Toledo, T. F. N., Santiago, J., Siqueira, J. de O., & Silveira, P. S. P. (2024). The role of schedules of reinforcement in the experimental analysis of social behavior. *Perspectives on Behavior Science, 47*(4), 717–738. https://doi.org/10.1007/s40614-024-00421-5
- Fantino, E. (1969). Choice and rate of reinforcement. *Journal of the Experimental Analysis of Behavior, 12*(5), 723–730. https://doi.org/10.1901/jeab.1969.12-723
- Sidman, M., & Tailby, W. (1982). Conditional discrimination vs. matching to sample: An expansion of the testing paradigm. *Journal of the Experimental Analysis of Behavior, 37*(1), 5-22. https://doi.org/10.1901/jeab.1982.37-5
