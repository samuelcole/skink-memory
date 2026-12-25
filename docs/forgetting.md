# What forgetting means

Four different things can happen to a memory. Only the last one removes its words from your disk.

| | What does it | What `recall` does | Can it be undone? |
| --- | --- | --- | --- |
| **Marked** | `memory_forget`, or a request to forget passed to `retain` | Still returns it, with `forgotten: true` | Yes |
| **Replaced** | `memory_edit`, or a newer statement that contradicts it | Returns the new words only | Not with a command. Say or write the old words again |
| **Sealed** | `forget` on the Open Memory Protocol interface, or a tombstone in an import | Never returns it | No |
| **Erased** | Deleting the storage folder | Has nothing left to find | No |

## Marked

`recall` returns a marked memory so that your program knows about it. Someone who asked an assistant to forget Karl doesn't want to hear about Karl, and a program that has never heard of him can't avoid the subject. So your program has to act on the mark: leave the memory out, or tell the model that it's forgotten and not to be brought up. If you ignore the field, forgetting does nothing.

`memory_list` never shows a marked memory.

There are two ways to mark one:

- **`memory_forget`** marks the one memory whose `id` you give.
- **A typed request**, such as "Forget what I said about Biscuit.", marks the memories it's about. The request is then saved as a memory of its own, "The user asked to forget Biscuit.", which isn't marked. `recall` can return it, and `memory_list` leaves it out. Without a model, only English requests are understood.

`memory_restore` takes the mark off. So does typing the memory again in the same words. The mark covers one memory: another that says the same thing in other words isn't affected.

## Sealed

The Open Memory Protocol interface (`--surface omp`) has a stronger `forget`. A sealed memory is never recalled, looked up or exported again, and importing an old copy doesn't bring it back. There's no command to undo it. The words are still in the files.

## Erased

No tool erases one memory. The words of marked, replaced and sealed memories stay in the storage folder as plain text, and deleting the folder is the only way to remove them.

## Copies

None of this reaches copies you've already made. An older export, a backup or another program's import keeps what it had. A new export leaves out sealed memories, but **includes the words of marked and replaced ones**. A model that has already been shown a memory has seen it.

[CONTRACT.md](../CONTRACT.md) has the exact rules.
