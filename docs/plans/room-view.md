# Plan: a painting on a wall, at its real size ("Room View")

## Goal
- A buyer sees how big a painting is in a real room before writing, which is Priya's question from item 33.
- It is the Room View you parked on 2026-11-10 (from artpal.com), now on its own.

## How the size fits, the core rule
- The painting's size comes from the sheet's `size` column (16 × 20 in, 11 × 14 in), never from the photo.
- Each room photo carries one known measure, for example "this sofa is 84 in wide" or "this wall is 120 in wide".
- From that, the page works out how many pixels one inch is, and draws the canvas at exactly that size.
- So a 16 × 20 hangs visibly larger than an 11 × 14 in the same room, which is the whole point.
- Portrait and landscape paintings turn the right way, from the `orientation` column.
- It hangs at a normal height: its centre about 57 in from the floor, or about 8–10 in above the sofa back.

## The paintings stay yours
- The picture on the wall is your own photo of the painting, placed by the page. No AI redraws the painting.
- A thin shadow and the canvas edge make it look hung, not pasted.

## The rooms
- 3 empty rooms to start: a living room with a sofa, a bedroom, and a hallway or dining wall.
- Light walls and calm furniture, so the room doesn't fight the painting.
- Source: free stock photos with a licence that allows use on a website, or images made once by the image generator. Both are your call. The generator uses credits.
- Each room is measured once (where the wall is, how wide the sofa is), and the numbers are saved in a small file, not in code.

## Where it shows
- A small "See it on a wall" link under the picture, in the painting's window and on its own page.
- It opens the first room, with buttons to switch rooms; it closes back to the painting.
- On a phone, one room at a time fills the screen.
- Only on Sveta's site at first. Olga gets it later only if she wants it.
- Greeting cards and postcards: no room view, since a card on a wall makes no sense.

## Checks before it goes live
- For every painting, check the rendered canvas width ÷ sofa width equals the real ratio, within 2%.
- Screenshots of 3 paintings × 3 rooms, on computer and phone, for you to look at.
- English and Russian labels.

## Open questions for you
- Stock photos or generated rooms?
- Which 3 rooms?
- Should a painting have its own room picked (for example, flowers in a kitchen)?
