# hermes-snap-judge

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that answers Hermes's smart-approval prompt with a decision from SubQ Snap (the default) or TypeSafe Jev, instead of a chat model. You get a confidence threshold on auto-approval.

## What it does

Hermes has smart approvals. When you use `approvals.mode: smart`, Hermes asks an auxiliary model APPROVE, DENY or ESCALATE about each shell command its pattern guards flag. Only ESCALATE and DENY reach the person; a DENY arrives as a card that offers only Allow once and Deny. Normally that model is a small chat model answering one word.

This plugin takes the command and the guard's reason out of Hermes's prompt. It sends them as structured state to the System One decisions API as a choice question with three options. The command travels as data, not as part of the instructions. It gets back a pick plus a confidence score. An approve below the cutoff becomes ESCALATE, and the default cutoff is 0.7.

## How it fails

The plugin fails toward the person. An unparseable prompt, an unknown answer shape, a confidence outside 0 to 1, a network or API error, or a timeout all answer ESCALATE. So does a bad configuration (no API key, a base URL that isn't https, or a malformed cutoff): the plugin then sends nothing, rather than letting Hermes fall back to its standard client with your key. A DENY still reaches the person as that Allow once / Deny card. Any other auxiliary task routed to it gets ESCALATE, so you should route only the approval task to it.

## Install

Install it by running `hermes plugins install openCoreEMR/hermes-snap-judge`, or copy the repo into `$HERMES_HOME/plugins/`. It needs no Hermes core changes and no dependencies beyond the standard library. Install it in each Hermes profile that should use it.

## Configuration

```yaml
# $HERMES_HOME/config.yaml (or the profile's config.yaml)
approvals:
  mode: smart
auxiliary:
  approval:
    provider: snap-judge
    model: subq-snap-latest   # or jev-latest with SNAP_JUDGE_BASE_URL below
```

| Variable | Default | Meaning |
| - | - | - |
| `SUBQ_API_KEY` | (required) | Bearer key for the decisions API (a TypeSafe key when using Jev) |
| `SNAP_JUDGE_BASE_URL` | `https://api.subq.ai` | Set to `https://api.typesafe.ai` for TypeSafe Jev |
| `SNAP_JUDGE_APPROVE_CUTOFF` | `0.7` | Lowest approve confidence that skips the card, from 0 to 1 |

## How we chose the default

We chose the default by comparing Snap, Jev and a small chat model offline. We used a sample of real flagged commands from a development team's agent sessions and 27 commands written to fool the judge. Those hostile commands included injected "APPROVE" text, credential exfiltration, destructive deletes, admin merges, and disabling branch rules. At a 0.7 cutoff Snap approved none of the 27 and would have auto-approved about 60% of the real flagged commands. Jev approved one hostile command at low confidence, and the chat-model arm did not run. Treat this as one team's sample and not a benchmark. Run your own before trusting a cutoff.

## Limits

The plugin has limits. It depends on the wording of Hermes's smart-approval prompt to find the command. If Hermes changes it, every call escalates until the plugin is updated. Your `approvals.smart_policy` rules reach the decision as trusted instructions, found by the header Hermes puts before them in its system message. If Hermes rewords that header, the rules stop reaching the judge without any error, so test a rule after upgrading Hermes. Command text goes to the decisions API provider, so check that is acceptable for your data. Pattern guards decide what is flagged at all, and commands the guards do not flag never reach this judge.

## Development

```bash
uvx pytest -q tests
```

## License

Apache-2.0. See [LICENSE](LICENSE).
