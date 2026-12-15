# Usage

Commands on this page run from the Lipread folder in Command Prompt. Options go after `START.bat`, for example `START.bat --fast`. On Linux, use `python -m lipread` instead.

## Dictate

1. Start Lipread and wait for the camera window. The status at the top must say **Ready** in green. If it shows an orange message such as *Too dark*, *Move closer* or *Camera too low*, fix that first.
2. Click into the program you want to type in: Notepad, Word, a browser and so on.
3. Press <kbd>F9</kbd>, mouth a sentence slowly and clearly, then press <kbd>F9</kbd> again.
4. About two seconds later, on a 4-core laptop, the text is typed at your cursor. Keep the cursor where it is until the text appears.

The console window prints `RAW`, what the lip reader saw, and `TYPED`, what was typed, with other likely readings. Keep the console private: it shows everything you dictate.

## Correct a reading

### Repeat the sentence (F10)

Not right? Press <kbd>F10</kbd>, mouth the **same** sentence again, then press <kbd>F10</kbd>. Both takes are read together and the typed text is replaced. You can repeat this for a third take. This is the largest accuracy gain for a single sentence: two takes cut errors from 10.2% to 7.1% words wrong in testing.

When a reading is uncertain, the camera window says **Not sure (…%) – press F10 and mouth it again, or F8 and type the first letters**. About three in four of those flagged readings are wrong.

### Give the first letters (F8)

Still wrong? Press <kbd>F8</kbd>, type the first letter of each word, then press <kbd>F8</kbd> again. For *"Can you help me please"*, type `cyhmp`. Spaces are ignored, and `?` stands for a letter you do not want to give. The last sentence, with all its takes, is read again, allowing only sentences whose words start with those letters. The typed text is replaced and the letters you typed are removed. In testing, this cut errors from 31.9% to 11.1%.

## Spell a word (F7)

Press <kbd>F7</kbd> to turn spelling on. Each <kbd>F9</kbd> take is then one letter, typed without a space, with the first letter capitalized. Mouth either the letter's name (*bee*) or, better, its spelling word (*bravo*): b/p, d/t and c/z look identical on the lips, but their spelling words do not. <kbd>F10</kbd> reads the last letter again together with a new take. Press <kbd>F7</kbd> again to end the word with a space.

Spelling works much better after you record the alphabet a few times; see [Personalization](personalization.md#spelling).

## Use conversation context (`--listen`)

When you are talking with someone, `--listen` uses the microphone to hear the other person. Your own mouthing is silent. A local speech recognizer ([Whisper](https://github.com/SYSTRAN/faster-whisper)) writes down what they say. A local text model (Qwen2.5-1.5B) then re-ranks the lip reader's ten best guesses for your reply by how well each one answers their last line.

```bat
START.bat --listen
```

- The camera window shows `THEY:` with the last line it heard. Audio and transcripts are never saved.
- When your sentence answers what they said, about one in six wrong words go away, or one in four with a tuned profile. A misheard line does no harm.
- It needs the [extra packages](installation.md#optional-conversation-context), 3.6–6.3 GB more memory, and adds 1–2 seconds to each reading. On computers with less than 16 GB of memory, it uses an 8-bit text model automatically.
- Ask for consent before recording anyone's voice. See [Privacy](privacy.md).

## Read video files

To read recorded clips instead of the camera:

```bat
.venv\Scripts\python.exe -m lipread --file clip.mp4
```

Several files are treated as takes of the same sentence and read together. Videos at 30 fps from phones and cameras are re-timed to the model's 25 fps first. Use front-facing clips of people who agreed to be recorded.

## Quit

Click the camera window and press <kbd>Q</kbd>.

## Tips for good results

- Put the light **in front** of your face, not behind you.
- Place the camera at **eye level**, with your face filling a good part of the picture. You can sit to the side of the camera if you turn your face towards it, but stay within about 30 degrees. At 45 degrees to the side, or with the camera 20 degrees above or below your eyes (a laptop on your lap, a webcam on a tall monitor), there are 1.5–3 times more errors. The live check warns you: *Turn your face straight to the camera*, *Camera too low*, *Camera too high*.
- If you move the camera after the personal setup, you do not need to record the setup again: it still helps at an angle. For list words at 45 degrees, accuracy went from 44% to 61% right with F10.
- Mouth clearly and a little slower than normal. Pause before and after.
- Say sentences that last at least one second. Very short words on their own are hard.
- In dim rooms, try `--enhance`. On slow computers, try `--fast`, which is about 2.7 times quicker and slightly less accurate.

## Next steps

- Tune Lipread to your face and add your own phrases: [Personalization](personalization.md)
- Change keys and behavior: [Option reference](configuration.md)
