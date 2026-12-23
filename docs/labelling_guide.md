# Labelling guide

The categories are the 12 top-level headings GeBIZ uses for business opportunities, with "Others" merged into "Miscellaneous". Their official subcategories are in [categories.csv](categories.csv). GeBIZ does not publish written definitions, so the rules below were written for this project.

1. Label what is mainly being bought, not who is buying. A cleaning contract for a hospital is `facilities`.
2. If a subcategory names the thing, use its category, even when it feels odd. Printing and courses are `admin_training`.
3. When a tender mixes several things, use the one it starts with or spends most words on. Supply with maintenance follows the item supplied.
4. Building something, or altering it once, is `construction`. Keeping a building running is `facilities`.
5. Advice, design, audit, legal work and supervision without the building work are `services` (Professional Services).
6. Software, networks, IT support and IT consultancy are `it_telecom`. Screens, cameras and audio equipment are `furniture_av`. CCTV and other security equipment is `facilities`.
7. Medical and laboratory equipment, consumables and medicines are `medical_lab`.
8. Running an event, catering and venues are `events_food`. Teaching people is `admin_training`.
9. Use `misc` when it is clear what is bought but no category fits.
10. Use `unclear` when the text does not say what is bought. Do not look the tender up.

## Decided along the way

These cases come up often, so they are settled here once. Add a line when a case is not covered, before labelling the next tender. If a new rule changes earlier answers, change all of them.

- Roads, drains, sewers, waterways and soil investigation are `construction`, also when they are being maintained.
- One-off repair, repainting and renovation are `construction`. Maintenance contracts and cyclical maintenance of buildings are `facilities`.
- Air conditioning, pumps, generators and fire systems are `facilities`, also when they are replaced or installed on their own. As part of a new building or rail line they are `construction`.
- Connecting gas, water and safety lines in laboratories is `facilities`.
- Research instruments, semiconductor tools, laboratory chemicals and gases are `medical_lab`. So is testing samples in a laboratory. Field and land surveys and studies are `services`. Questionnaire and opinion surveys are `admin_training`.
- Machines that make things, such as 3D printers and forming machines, are `workshop`.
- Medical check-ups and tests are `medical_lab`. Health and social programmes are `services`.
- Buying, hiring, driving or servicing vehicles and boats is `transport`. So are school trips abroad.
- Teaching content is `admin_training`, printed or digital. Software platforms are `it_telecom`.
- Exhibitions and trade show stands are `events_food`.
- Insurance, banking, marketing, transcription and outsourced staff are `services`.
- Disposal of chemical waste is `services`. Disposal of equipment and other waste is `misc`.
