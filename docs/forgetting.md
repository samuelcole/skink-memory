# What forgetting means

Five different things can happen to a memory. Only the last one removes its words from your disk.

| | What does it | What `recall` does | Can it be undone? |
| --- | --- | --- | --- |
| **Marked** | `memory_forget`, or a request to forget passed to `retain` | Still returns it, with `forgotten: true` | Yes, with `memory_restore` or by typing the same words again |
| **Replaced** | `memory_edit`, or, with a model attached, a newer statement that contradicts it | Returns the new words only | Not with a command. Say or write the old words again |
| **Deleted** | The `delete` tool, which finds memories by a query, or by their exact words without a model | Never returns it | Not with a command |
| **Sealed** | `forget` on the Open Memory Protocol interface, or a tombstone in an import | Never returns it | No |
| **Erased** | Deleting the storage folder | Has nothing left to find | No |

## Marked

`recall` returns a marked memory so that your program knows about it. Someone who asked an assistant to forget Karl doesn't want to hear about Karl, and a program that has never heard of him can't avoid the subject. So your program has to act on the mark: leave the memory out, or tell the model that it's forgotten and not to be brought up. If you ignore the field, forgetting does nothing.

`memory_list` never shows a marked memory.

There are two ways to mark one:

- **`memory_forget`** marks the one memory whose `id` you give.
- **A typed request**, such as "Forget what I said about Biscuit.", marks the memories it's about. Without a model, only English requests are understood.

**A typed request leaves the name behind.** It's saved as a memory of its own, "The user asked to forget Biscuit.", and that one isn't marked. `recall` returns it with `matched_forget: true` if it matched a fact, even one already marked. One match is enough: if the same request missed another fact, the model may see that fact without the warning. Leave those requests out of automatic prompts too, even after the person says the fact again. An unmatched request can be the only sign the person asked. For older requests without a recorded outcome, only an existing link to a still-marked fact gives the flag. A missing link or a fact since restored can leave the name in the prompt. `memory_list` leaves all requests out.

`memory_restore` takes the mark off, if your program kept the memory's `id`: `memory_list` won't give it to you again. So does typing the memory again in the same words, in a message typed after it was forgotten. If the order can't be told, it stays forgotten. The mark covers one memory: another that says the same thing in other words isn't affected.

## Sealed

The Open Memory Protocol interface (`--surface omp`) has a stronger `forget`. A sealed memory is never recalled or looked up again, it's left out of new exports, and importing an old copy doesn't bring it back. There's no command to undo it. The words are still in the files.

With a model attached, one message can become several memories. If you seal one of them, the message itself is no longer recalled or exported with the others. They stay, in their own words. Another memory that says the same thing in other words stays too.

## Erased

No tool erases one memory. The words of marked, replaced, deleted and sealed memories stay in the storage folder as plain text, and deleting the folder is the only way to remove them.

## Copies

None of this reaches copies you've already made. An older export, a backup or another program's import keeps what it had. A new export **includes the words of marked, replaced and deleted memories**, but not of sealed ones. A model that has already been shown a memory has seen it.

On macOS and Linux, the server sets owner-only permissions on stores it recognizes and exports it writes with `--out` or `--bundle`. This depends on the disk honoring Unix permissions and doesn't remove separate access lists. A copy you make yourself has whatever permissions you give it.

[CONTRACT.md](../CONTRACT.md) has the exact rules.
