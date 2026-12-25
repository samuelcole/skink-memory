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

**The request is a memory too, and it repeats the words.** Both ways of marking below also save what was asked, such as "The user asked to forget Biscuit." It isn't `forgotten`, because it's the newest thing the person said about Biscuit. `recall` returns it with `forget_request: true`. If you leave out forgotten memories, leave this out as well, or the words still reach your model.

`memory_list` never shows a marked memory, or a request.

There are two ways to mark one:

- **`memory_forget`** marks the one memory whose `id` you give, and saves "The user asked to forget that" followed by the memory. You can pass a `reason`. It's kept only once a model has found no password in it, and only a new export contains it: `recall` and `memory_list` never return it.
- **A typed request**, such as "Forget what I said about Biscuit.", marks the memories it's about. Without a model, it has to be in English and give a name: "Forget that I like tea." is saved, but marks nothing. A name that stands only beside another capitalized word may be part of a longer one, so "Forget Ann" doesn't mark "I live in Ann Arbor." or "Ann Smith is my dentist." With a model, the model decides. `memory_forget` always works.

`memory_restore` takes the mark off, and takes back the request that `memory_forget` saved, if your program kept the memory's `id`: `memory_list` won't give it to you again. Typing the memory again in the same words takes the mark off too, but the request stays. The mark covers one memory: another that says the same thing in other words isn't affected.

## Sealed

The Open Memory Protocol interface (`--surface omp`) has a stronger `forget`. A sealed memory is never recalled or looked up again, it's left out of new exports, and importing an old copy doesn't bring it back. There's no command to undo it. The words are still in the files.

**A new export can still contain the words of a sealed memory.** With a model attached, one message can become several memories, and each is exported with the whole message. If you seal one of them, the others still carry its words.

## Erased

No tool erases one memory. The words of marked, replaced, deleted and sealed memories stay in the storage folder as plain text, and deleting the folder is the only way to remove them.

## Copies

None of this reaches copies you've already made. An older export, a backup or another program's import keeps what it had. A new export **includes the words of marked, replaced and deleted memories**, and sometimes of sealed ones, as above. A model that has already been shown a memory has seen it.

[CONTRACT.md](../CONTRACT.md) has the exact rules.
