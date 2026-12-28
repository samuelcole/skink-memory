# Agent instructions

## Design check

Before changing who owns stored state or policy, or how callers use it, trace one operation through the public interface to the store. In the plan, name the authority, which side depends on which, a simpler alternative, what can go away and a test at that boundary. For example, can a retry after reopening the store still save a message twice? Local edits need no extra paperwork.

Keep experiments reversible and consolidate or remove them before readiness. In recall evaluations, reserve held-out variants. Even in prototypes, block keyword lists, semantic regexes or case-specific branches that guess intent or patch model misses. Parsing a record format is fine. Review original failures and unassisted model results alongside system results, including retries and fallbacks. Don't loosen tests or scoring.

Apply the same recall rules to every publisher's declared capabilities and explicitly learned behavior. Don't favor demos through tool-name fingerprints, host-specific prompt hints or privileged defaults. Verify generality with renamed tools and an unrelated site, respecting each site's memory boundaries.

Before readiness, have an independent reviewer follow that operation through the resulting system, including companion changes. Recheck interactions when combining heads. Even with green tests, hold for a material regression such as requiring every caller to maintain its own deduplication history. Record the evidence, harm, simpler remedy and passing condition with the reviewed heads in the handoff. Recheck the fix and affected paths only; take unresolved tradeoffs to the maintainer. Neither file size nor taste warrants a hold; splitting files alone doesn't fix ownership.

## Commit attribution

Every commit an AI agent writes, or substantially helps write, ends with a `Co-Authored-By` trailer. It names the model that did the work, with its version, and the harness that ran it. Workers that commit under a coordinator's brief do this too.

```text
Co-Authored-By: <model and version> (<harness>) <model vendor's address>
```

For example:

```text
Co-Authored-By: Claude Opus 5.6 (Claude Code) <noreply@anthropic.com>
Co-Authored-By: gpt-6.3-astra (Pi) <codex@openai.com>
```

- Name the model that actually ran, not the one you asked for.
- Use the model vendor's address, not the harness's: `noreply@anthropic.com` for Anthropic, `codex@openai.com` for OpenAI. For another vendor, use the address of its official GitHub account if it has one.
- If your harness adds its own trailer, replace it with one in this format. Don't add a second.
- A squash merge replaces the branch's commit messages, so its message carries one trailer for each model and harness that wrote them.
- Leave older commits as they are.
