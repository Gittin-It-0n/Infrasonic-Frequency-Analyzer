# Infrasonic Frequency Analyzer
A tool for mapping and cataloging low frequency sounds
## How it works
Users input a short wave file (details in REQUIREMENTS.txt) which is then analyzed in three stages
- each stage outputs a spectrogram, a waveform, a list of key data points, and clustering information related to these data points
  1. The raw WAV file is analyzed
  2. An adjustable low-pass filter is applied to remove basic background noise
  3. The file is processed though multi-stage compression in conjunction with the low-pass filter to boost target ranges while squashing upper ranges in order to further reduce noise.
- Data points can be exported into a CSV file for further collation and analyses.  
## Applicable Usage
- Designed as a FLOSS option for biologists facing limitations while working with animals that create sounds in the 1-20hz range.
- These frequencies could also be used to monitor industry, infrastructure, and geological events as well - any occurrence that generates an inaudible "rumble" can be analyzed and potentially finger-printed.  
### About the Project
I took this on as a passion project, having both studied biology and being a music enthusiast that had been playing around with Linux Sound Plugins. I had developed a basic signal chain together to allow me watch movies on my monitor with the IMAX quality sound effects causing that annoying buzz, now I had to use the polar opposite of that logic.
Building the rack in Carla using the LSP plugins provided Proof of Concept, I had research to do. First I looked into why my concept worked, then incorporated cited research into the development pipeline to build as a standalone python script.
The script is designed be ran locally create a database ready output, creating a directory with the CSV and graphics files with ISO style time-stamping. This keeps the files easy to find for humans and ready to parse for future collation.
The data structure and ease of automation is great for server use, but not the most user-friendly option for on-the-spot analysis in the field, so I finally ported it into an html app for simple browser use.  
