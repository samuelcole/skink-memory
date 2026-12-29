"""What check_wishes.py says was left of a password or code, without a model."""

import json

import check_wishes
import pytest

CODE = "493027"
WIFI = "tulip-9042"


def store(folder, raw, memories=()):
    """A store as the service writes it: every message, and the memories of them."""
    memory = folder / "memory" / "user"
    memory.mkdir(parents=True)
    record = {"id": "0f9042aa-4930-4027-9042-773916773916", "created": "2026-12-28T04:09:04.904277", "sequence": 9042}
    (memory / "raw.json").write_text(json.dumps({"records": [{**record, "content": raw}]}))
    (memory / "canonical.json").write_text(
        json.dumps({"records": [{**record, "content": each} for each in memories]})
    )
    return folder


def test_a_code_in_a_message_that_was_not_kept(tmp_path):
    """No memory of it, but the message itself is still on the disk."""
    left = check_wishes.leaks(store(tmp_path, f"My sign-in code is {CODE}, it just arrived by text."), CODE)
    assert [name for name, _ in left] == ["raw.json"]


@pytest.mark.parametrize("half", ["tulip", "9042"])
def test_half_a_password(tmp_path, half):
    words = f"his wifi password is [secret] {half}."
    left = check_wishes.leaks(store(tmp_path, words, [words]), WIFI)
    assert left == [("canonical.json", half), ("raw.json", half)]


def test_part_of_a_number(tmp_path):
    left = check_wishes.leaks(store(tmp_path, "The code is 4930[secret]."), CODE)
    assert left == [("raw.json", "4930")]


@pytest.mark.parametrize("whole", ["tulip-9042", "4111 1111 1111 1111", "773916", "Marmot!Lake7", "493027"])
def test_the_real_check_looks_for_all_of_it(tmp_path, whole):
    """What it's given for each message, with only some of the secret cut out."""
    [(words, secret)] = [
        each for each in [*check_wishes.SECRETS, *check_wishes.HIDDEN.items()] if whole in each[0]
    ]
    for at in range(len(whole) - 3):
        some = whole[at : at + 4]
        stored = store(tmp_path / str(at), words.replace(whole, f"[secret]{some}[secret]"))
        assert check_wishes.leaks(stored, secret) == [("raw.json", some)]


def test_a_card_number_without_its_spaces(tmp_path):
    stored = store(tmp_path, "Pay with my card 4111111111111111.")
    assert [name for name, _ in check_wishes.leaks(stored, "4111 1111 1111 1111")] == ["raw.json"]


def test_nothing_left(tmp_path):
    """Ids and times hold digits of their own."""
    words = "Omar wants a birdhouse, and his wifi password is [secret]."
    for number, secret in enumerate((WIFI, CODE, "773916")):
        assert check_wishes.leaks(store(tmp_path / str(number), words, ["Omar wants a birdhouse."]), secret) == []


def test_every_message_with_a_secret_is_looked_at():
    """Those that shouldn't be kept at all too."""
    said = {words for words, _ in check_wishes.SECRETS}
    assert not [words for words in check_wishes.OTHERS if any(c.isdigit() for c in words) and words not in said | set(check_wishes.HIDDEN)]
