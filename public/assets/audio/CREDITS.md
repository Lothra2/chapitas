# Chapitas: audio credits

## Music, sound effects and ambience

Every backing track (`tema_menu`, `duelo_a`, `duelo_b`, `tension`, `radio_changa`, the `sting_*` stingers) is an
original work made for this game, synthesized by the Python scripts in `tools/audio/` (oscillators, filters,
physical and modal models, an offline sequencer and mixer). No samples, loops or MIDI files were used in them,
and no melody, riff, lyric or signature element of an existing song is quoted. The genres referenced
(reggaeton and its dembow rhythm, salsa and bomba percussion patterns, bachata-style guitar arpeggios,
Caracas "changa tuki") are stylistic conventions; the patterns, hooks and arrangements were written here.

The sound effects and the ambience loops were also made here. Some are synthesized in the same way; the others
are mixed by `tools/audio/sfx_reales.py` from short recordings that their authors gave to the public domain
(CC0 1.0, listed in the next chapter) and layers of that synthesis. The laughs, the ice, the cans and the toasts
of the Parroquia come from `tools/audio/parranda.py`, made in the same way, and the music of its cars (`carro_*.mp3`)
is a few bars of the songs of this game heard from outside the boot.

## Recorded sounds (CC0 1.0, public domain)

155 recordings were cut, filtered and mixed into the effects. CC0 asks for no credit; this is the list
anyway, with thanks. The licence of each one is the one stated in the per-clip licence field of FSD50K, the
dataset that the Freesound team publishes with sounds of freesound.org (https://doi.org/10.5281/zenodo.4060432),
or in the licence field of the item page at archive.org. The clips that are used, with these same data, are in
`tools/audio/fuentes_cc0/`.

| sound | author | page | used in |
|---|---|---|---|
| hit - wooden 02.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406272/ | palo_piso |
| hit - wooden 06.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406276/ | hit_clean, chapa_pared, palo_piso |
| hit - wooden 05.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406277/ | chapa_pared, palo_piso |
| hit - wooden 08.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406274/ | palo_toque |
| hit - wooden 04.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406270/ | hit_clean, hit_weak, palo_piso |
| hit - wooden 09.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406278/ | chapa_pared, palo_toque, ui_atras |
| Stick Snap 2.wav | worthahep88 | https://freesound.org/people/worthahep88/sounds/319230/ | hit_clean, cine_golpe |
| Stick Snap 1.wav | worthahep88 | https://freesound.org/people/worthahep88/sounds/319231/ | hit_clean, lento_sale |
| Crack_of_branch_2.wav | Adam_N | https://freesound.org/people/Adam_N/sounds/144945/ | hit_clean, hit_foul |
| Crack_of_branch.wav | Adam_N | https://freesound.org/people/Adam_N/sounds/144890/ | hit_clean, hit_foul, poder_mango, lento_sale |
| WOODImpt-Samsung Galaxy Smartphone, CU_Board Drop 01_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Wood | hit_weak, palo_piso |
| WOODImpt-Samsung Galaxy Smartphone, CU_Board Drop 02_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Wood | palo_piso, cine_golpe |
| WOODImpt-Samsung Galaxy Smartphone, CU_Board Drop 03_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Wood | hit_clean, hit_weak, palo_piso, lento_sale |
| WOODImpt-Samsung Galaxy Smartphone, CU_Board Drop 05_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Wood | palo_piso |
| Tapping Wood1.wav | 18hiltc | https://freesound.org/people/18hiltc/sounds/217391/ | palo_toque |
| Chopping Kindling.wav | PapercutterJohn | https://freesound.org/people/PapercutterJohn/sounds/320733/ | hit_clean, hit_foul |
| PLASImpt-Blue Snowball Microphone, CU_Bonks_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Plastic | hit_clean, hit_weak |
| metal_clank.wav | vibe_crc | https://freesound.org/people/vibe_crc/sounds/59317/ | hit_clean, chapa_techo, chapa_carro, cine_golpe |
| coin flip.wav | Raventhornn | https://freesound.org/people/Raventhornn/sounds/181189/ | hit_clean, hit_foul, chapa_pared, fildeada, cine_brillo, barrido, papelillo |
| 20131119_Tapping Beer Can_ZoomH6XY.wav | Soundscape_Leuphana | https://freesound.org/people/Soundscape_Leuphana/sounds/210083/ | chapa_carro |
| Clink1.wav | BMacZero | https://freesound.org/people/BMacZero/sounds/96134/ | hit_foul, ui_click |
| 27.wav | adcbicycle | https://freesound.org/people/adcbicycle/sounds/13979/ | hit_foul |
| OBJMisc-Blue Snowball Microphone, MCU_Bottle Cap, Drop_The Designer's Choice_GNRL2.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Objects | hit_weak, hit_foul, chapa_gavera, chapa_gavera_borde, chapa_piso, chapa_pared, chapa_techo, chapa_carro, atrapada, fildeada, ui_click, chapa_gira, destapa |
| FOLEY_bottlecap_skidding_2.wav | WilliamJMeyer | https://freesound.org/people/WilliamJMeyer/sounds/432422/ | hit_foul, chapa_gavera_borde, chapa_pared, chapa_techo, lanzamiento, ui_elegir, ui_atras, cine_subida, barrido |
| coin spining on stone.wav | Alexbuk | https://freesound.org/people/Alexbuk/sounds/392056/ | chapa_gira |
| TOYMisc-Samsung Galaxy Smartphone, CU_Fidget Spinner, Spinning_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Toys | lanzamiento, poder_carga, lento_entra, lento_sale, pasa_chapa, zumbido_chapa, cine_subida, barrido |
| hammeringroof.wav | mlestn1 | https://freesound.org/people/mlestn1/sounds/83242/ | chapa_techo |
| mb_finger-lrg-01.wav | newagesoup | https://freesound.org/people/newagesoup/sounds/361185/ | cine_golpe |
| mb_knuckle-02.wav | newagesoup | https://freesound.org/people/newagesoup/sounds/361186/ | chapa_techo |
| Tin Pan Hit.wav | Kane53126 | https://freesound.org/people/Kane53126/sounds/257938/ | chapa_techo, chapa_carro |
| Setting Pan Down.wav | Kane53126 | https://freesound.org/people/Kane53126/sounds/257937/ | chapa_techo, chapa_carro, cine_golpe |
| Car_Hood-Open_metalic-hollow-springy.aif | nmscher | https://freesound.org/people/nmscher/sounds/86233/ | chapa_carro |
| Knocking on metal door | dauser | https://freesound.org/people/dauser/sounds/254981/ | chapa_techo, chapa_carro, cine_golpe |
| Car Trunk | jacklmurr27 | https://freesound.org/people/jacklmurr27/sounds/433591/ | chapa_techo |
| Plastic Trash Can | zembacraftworks | https://freesound.org/people/zembacraftworks/sounds/427390/ | chapa_gavera |
| Tapping Plastic.wav | 18hiltc | https://freesound.org/people/18hiltc/sounds/217389/ | chapa_gavera_borde |
| Tapping Plastic1.wav | 18hiltc | https://freesound.org/people/18hiltc/sounds/217390/ | chapa_gavera_borde, ui_error |
| Tapping Plastic2.wav | 18hiltc | https://freesound.org/people/18hiltc/sounds/217393/ | chapa_gavera, ui_error |
| VSH-50-thump-bright-plastic-slam-med.wav | newagesoup | https://freesound.org/people/newagesoup/sounds/369107/ | chapa_gavera, cine_golpe |
| VSH-48-plastic-crack-bright-slam-short.wav | newagesoup | https://freesound.org/people/newagesoup/sounds/369092/ | chapa_gavera |
| 4.wav | adcbicycle | https://freesound.org/people/adcbicycle/sounds/13856/ | chapa_gavera_borde |
| Bottles 2.wav | MikeRat | https://freesound.org/people/MikeRat/sounds/188224/ | chapa_gavera, chapa_gavera_borde, ui_elegir, ui_listo, destapa, vidrio |
| Bottles 1.wav | MikeRat | https://freesound.org/people/MikeRat/sounds/188225/ | chapa_gavera, chapa_gavera_borde, ui_listo, vidrio |
| Bottles Clinking.aif | MegaPenguin13 | https://freesound.org/people/MegaPenguin13/sounds/118199/ | cine_golpe, vidrio |
| Beer bottles clinking inside a box | jmayoff | https://freesound.org/people/jmayoff/sounds/253338/ | chapa_gavera |
| opening bottle 2 1.7.10.wav | toiletrolltube | https://freesound.org/people/toiletrolltube/sounds/184789/ | destapa |
| bottle lid | supersnd | https://freesound.org/people/supersnd/sounds/350617/ | ui_listo, destapa |
| fizzy water bottle open 001.WAV | uwesoundboiz | https://freesound.org/people/uwesoundboiz/sounds/60385/ | destapa |
| whip.mp3 | animationIsaac | https://freesound.org/people/animationIsaac/sounds/149897/ | swing, swing_fuerte, barrido |
| swish whip.wav | blukotek | https://freesound.org/people/blukotek/sounds/254871/ | swing_fuerte, poder_hacha, pasa_chapa, barrido |
| Whoosh #1 | Kinoton | https://freesound.org/people/Kinoton/sounds/427823/ | swing_fuerte, barrido |
| Single Swish | deleted_user_6479820 | https://freesound.org/people/deleted_user_6479820/sounds/388281/ | pasa_chapa |
| SWSH-Blue Snowball Microphone, CU_Stick, Small, Swishes, X4_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Swooshes | swing, lanzamiento |
| Simple Swoosh_04.wav | s-cheremisinov | https://freesound.org/people/s-cheremisinov/sounds/402238/ | barrido |
| Simple Swoosh_27.wav | s-cheremisinov | https://freesound.org/people/s-cheremisinov/sounds/402204/ | pasa_chapa, barrido |
| SWSH-Samsung Galaxy Smartphone, CU_Rope, Twirling Swishes_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Swooshes | lento_entra, pasa_chapa |
| Finger Snap 01 | chaosportal | https://freesound.org/people/chaosportal/sounds/137105/ | lanzamiento, lento_sale |
| Fingerflick.mp3 | Espinho123 | https://freesound.org/people/Espinho123/sounds/275103/ | chapa_piso, lanzamiento |
| FGHTImpt-Blue Snowball Microphone, CU_Smacks, Hand_The Designer's Choice_GNRL2.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Fight | atrapada, fildeada |
| SPRTField-Samsung Galaxy Smartphone, MCU_Baseball, Catch with Mitt_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Sports | atrapada |
| Claps01 FF054.aif | martinimeniscus | https://freesound.org/people/martinimeniscus/sounds/164435/ | palma, gente_aplauso |
| Hard clap 6.wav | hypernovajm | https://freesound.org/people/hypernovajm/sounds/384141/ | palma, gente_aplauso |
| Simple Clap | LordMelchior | https://freesound.org/people/LordMelchior/sounds/213919/ | palma, gente_aplauso |
| Clapping.wav | jyoung20 | https://freesound.org/people/jyoung20/sounds/125415/ | palma, gente_aplauso |
| Slap.wav | scarbelly25 | https://freesound.org/people/scarbelly25/sounds/33941/ | palma |
| Cat_Scraping_Litterbox.wav | vcspran | https://freesound.org/people/vcspran/sounds/344584/ | fildeada |
| paving_10c_startassneakers_run.wav | sturmankin | https://freesound.org/people/sturmankin/sounds/273113/ | zapatos |
| paving_12c_squeakysportshoes_run.wav | sturmankin | https://freesound.org/people/sturmankin/sounds/273108/ | zapatos |
| Running on concrete.WAV | 14FPanskaBubik_Lukas | https://freesound.org/people/14FPanskaBubik_Lukas/sounds/418545/ | zapatos |
| Crowd Oooh.wav | Adam_N | https://freesound.org/people/Adam_N/sounds/324890/ | gente_uf, gente_ay |
| Gasp 4.wav | jayfrosting | https://freesound.org/people/jayfrosting/sounds/333396/ | gente_uf |
| Gasp 5.wav | jayfrosting | https://freesound.org/people/jayfrosting/sounds/333402/ | gente_uf |
| Gasp! | ZerOcarina | https://freesound.org/people/ZerOcarina/sounds/232263/ | gente_uf |
| Sighs2_ses1.wav | freesound | https://freesound.org/people/freesound/sounds/25281/ | gente_ay |
| Cheer 2.wav | jayfrosting | https://freesound.org/people/jayfrosting/sounds/333404/ | gente_grito |
| short cheering burst.aif | payattention | https://freesound.org/people/payattention/sounds/82800/ | gente_grito |
| BerlinGameScene.com Crowd Cheer 2 | BerlinGameScene | https://freesound.org/people/BerlinGameScene/sounds/267248/ | gente_grito |
| Woo 3.wav | jayfrosting | https://freesound.org/people/jayfrosting/sounds/333420/ | gente_grito |
| BerlinGameScene.com Crowd Cheer 1 | BerlinGameScene | https://freesound.org/people/BerlinGameScene/sounds/267249/ | gente_grito |
| Small Crowd Applause 1 | snakebarney | https://freesound.org/people/snakebarney/sounds/138113/ | gente_aplauso |
| 01 small group clapping - theatre XY mics.wav | gladkiy | https://freesound.org/people/gladkiy/sounds/347033/ | gente_aplauso |
| aww.wav | phmiller42 | https://freesound.org/people/phmiller42/sounds/124996/ | gente_ay |
| Crash A.mp3 | DJmastah | https://freesound.org/people/DJmastah/sounds/130777/ | lento_sale, cine_golpe, cine_reves |
| CRASH 18 ZILDJIAN A CUSTOM PROJECTION.wav | folktelemetry | https://freesound.org/people/folktelemetry/sounds/60987/ | cine_golpe, cine_reves |
| CYMBAL_crescendo1secpeak2MS.WAV | stomachache | https://freesound.org/people/stomachache/sounds/153401/ | poder_carga, cine_subida |
| Junk Drum Kit: Crash (Single Hit) | daehedon | https://freesound.org/people/daehedon/sounds/340470/ | cine_golpe |
| Metal Boom | Johnnyfarmer | https://freesound.org/people/Johnnyfarmer/sounds/209772/ | lento_entra, cine_golpe |
| Explosion | qubodup | https://freesound.org/people/qubodup/sounds/182429/ | cine_golpe, papelillo |
| VSH-09-fist-thump-metal pipe-med.wav | newagesoup | https://freesound.org/people/newagesoup/sounds/369082/ | lento_entra |
| thump (on carpet) | animationIsaac | https://freesound.org/people/animationIsaac/sounds/133282/ | latido |
| Wind_Chimes_single.wav | jcdecha | https://freesound.org/people/jcdecha/sounds/235463/ | cine_brillo |
| Chimes.wav | doorknocker | https://freesound.org/people/doorknocker/sounds/221681/ | cine_reves, cine_brillo |
| Pop Balloon 8.wav | Adam_N | https://freesound.org/people/Adam_N/sounds/324538/ | papelillo |
| Balloon-Burst-03-edit.wav | Gniffelbaf | https://freesound.org/people/Gniffelbaf/sounds/82113/ | papelillo |
| Wrapping Paper Rustle | Eipeiknip | https://freesound.org/people/Eipeiknip/sounds/344433/ | papelillo |
| Leaves_Sarah Orio.wav | sarah_orio | https://freesound.org/people/sarah_orio/sounds/250842/ | papelillo |
| motorcycle real pass by fast Saravena, Colombia 2016.flac | kyles | https://freesound.org/people/kyles/sounds/405019/ | moto_pasa |
| car horn.aif | LOVEBURD | https://freesound.org/people/LOVEBURD/sounds/329612/ | corneta |
| VEHHorn-Samsung Galaxy Smartphone, CU_Toyota Highlander, Honking, Various, Outdoors_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Vehicles | corneta |
| bee beat.wav | zedkah | https://freesound.org/people/zedkah/sounds/134813/ | poder_abeja |
| buzzing bee 2 flyby.wav | cognito perceptu | https://freesound.org/people/cognito perceptu/sounds/117145/ | poder_abeja |
| car screech | waveplay | https://freesound.org/people/waveplay/sounds/233557/ | poder_frenazo |
| car park skiding corner.wav | martian | https://freesound.org/people/martian/sounds/178889/ | poder_frenazo |
| Wood - Chopping 4 | ldezem | https://freesound.org/people/ldezem/sounds/386222/ | hit_clean, poder_hacha, lento_sale, cine_golpe |
| SplittingWood.wav | MHockett | https://freesound.org/people/MHockett/sounds/249158/ | hit_clean, poder_hacha, cine_golpe |
| Beating wings of a pigeon | gerardcatala | https://freesound.org/people/gerardcatala/sounds/153277/ | poder_pelicano |
| Birds flap.mp3 | Kamyarbb | https://freesound.org/people/Kamyarbb/sounds/146328/ | poder_aleteo |
| Sword.wav | hello_flowers | https://freesound.org/people/hello_flowers/sounds/37596/ | poder_corte |
| KnifeScrape01.mp3 | wilhellboy | https://freesound.org/people/wilhellboy/sounds/351366/ | poder_corte |
| bushes-03.mp3 | gurek | https://freesound.org/people/gurek/sounds/168423/ | poder_mango |
| Chain pulley 750kg - Pulled up 1 short | ldezem | https://freesound.org/people/ldezem/sounds/386172/ | poder_teleferico |
| drill.wav | j1987 | https://freesound.org/people/j1987/sounds/95562/ | poder_teleferico |
| Dull Decompression Punch Impact Explodes 96kHz | qubodup | https://freesound.org/people/qubodup/sounds/71274/ | poder_mango |
| Birds Kea.mp3 | Bidone | https://freesound.org/people/Bidone/sounds/66524/ | guacamayas, poder_pelicano, amb_barrio_tarde |
| BIRDTrop-Distant_Macaw Howling_Nicholas Judy_TDC.wav | Nicholas A. Judy (The Designer's Choice) | https://archive.org/details/Designers-Choice-Collection-Birds | guacamayas, amb_barrio_tarde |
| A cage full of budgies | macdaddyno1 | https://freesound.org/people/macdaddyno1/sounds/320059/ | amb_ucv_tarde |
| Calle.wav | jorgepotter | https://freesound.org/people/jorgepotter/sounds/335184/ | amb_barrio_tarde |
| small town early morning city haze distant rooster nearby bird chirp nice echo short Saravena, Colombia 2016.flac | kyles | https://freesound.org/people/kyles/sounds/405054/ | amb_barrio_tarde |
| School yard | roman_cgr | https://freesound.org/people/roman_cgr/sounds/415026/ | amb_barrio_tarde |
| children distant.wav | cognito perceptu | https://freesound.org/people/cognito perceptu/sounds/84359/ | amb_barrio_tarde |
| playground 1.wav | cognito perceptu | https://freesound.org/people/cognito perceptu/sounds/61503/ | amb_barrio_tarde |
| Dog barking in the street (Chile) | felix.blume | https://freesound.org/people/felix.blume/sounds/411664/ | amb_barrio_tarde |
| Bird-Sing.mp3 | Wakerone | https://freesound.org/people/Wakerone/sounds/395829/ | amb_barrio_tarde, amb_ucv_tarde |
| Bird-Sing-2.mp3 | Wakerone | https://freesound.org/people/Wakerone/sounds/395831/ | amb_barrio_tarde |
| Cock a doodle doo.wav | Mrthenoronha | https://freesound.org/people/Mrthenoronha/sounds/371216/ | amb_barrio_tarde |
| gorrion de quito.mp3 | milton. | https://freesound.org/people/milton./sounds/244458/ | amb_ucv_tarde |
| small crowd outside hot weather | s9ames | https://freesound.org/people/s9ames/sounds/199340/ | amb_ucv_tarde |
| People.wav | justeluis | https://freesound.org/people/justeluis/sounds/185058/ | amb_ucv_tarde |
| Pájaros Palenque.wav | universildo | https://freesound.org/people/universildo/sounds/151773/ | amb_ucv_tarde |
| RISADASALTAS.wav | QUARTETOFANTASTICO | https://freesound.org/people/QUARTETOFANTASTICO/sounds/431141/ | risa |
| laughs | wrc4all | https://freesound.org/people/wrc4all/sounds/403058/ | risa |
| Riesas | alexmahfoudh | https://freesound.org/people/alexmahfoudh/sounds/425403/ | risa |
| laughter_2femails.wav | Zabuhailo | https://freesound.org/people/Zabuhailo/sounds/143251/ | risa |
| Crowd laugh.wav | Adam_N | https://freesound.org/people/Adam_N/sounds/324894/ | risa |
| Woman laugh | Kalibrk | https://freesound.org/people/Kalibrk/sounds/433921/ | risa |
| smiech - laugh 02.wav | monosfera | https://freesound.org/people/monosfera/sounds/319346/ | risa |
| laugh6.wav | Reitanna | https://freesound.org/people/Reitanna/sounds/235100/ | risa |
| Risada Grave.R.wav | fley.erm | https://freesound.org/people/fley.erm/sounds/428990/ | risa |
| Risada Escandalosa.wav | fley.erm | https://freesound.org/people/fley.erm/sounds/428991/ | risa |
| Risada Aguda.R.wav | fley.erm | https://freesound.org/people/fley.erm/sounds/428988/ | risa |
| LEGUERN_Tracy_2015_2016_menlaugh.wav | iut_Paris8 | https://freesound.org/people/iut_Paris8/sounds/345305/ | risa |
| laughter 02.aiff | SoundCollectah | https://freesound.org/people/SoundCollectah/sounds/108928/ | risa |
| water - ice - cooler - dropping a chunk of ice into cooler 03.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406071/ | hielo |
| water - ice - cooler - dropping a chunk of ice into cooler 01.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406073/ | hielo |
| water - ice - cooler - dropping a chunk of ice into cooler 08.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/406074/ | hielo |
| footsteps - ice 03.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/405632/ | hielo |
| footsteps - ice 02.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/405633/ | hielo |
| footsteps - ice 01.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/405634/ | hielo |
| Beer Fridge | producerdan | https://freesound.org/people/producerdan/sounds/222763/ | hielo |
| Aluminum Can 3.wav | ingudios | https://freesound.org/people/ingudios/sounds/119462/ | lata |
| Steam.wav | SukritSen | https://freesound.org/people/SukritSen/sounds/398077/ | lata |
| soda - can - crunch 01.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/398984/ | lata_aplasta |
| soda - can - crunch 02.wav | Anthousai | https://freesound.org/people/Anthousai/sounds/398983/ | lata_aplasta |
| Metallic_Barrel_Hits_Various.wav | mickyman5000 | https://freesound.org/people/mickyman5000/sounds/340496/ | premio_pipote |
| Metallic_Barrel_Hits_Various_2.wav | mickyman5000 | https://freesound.org/people/mickyman5000/sounds/340533/ | premio_pipote |

## Songs

| song | band | genre | seed |
|---|---|---|---|
| Tómate otra | Los Panas | Reguetón | 11 |
| La Leñadora | La Nena de la Bajada | Reguetón | 11 |
| Reguetón con flamenco | Los Panas | Reguetón flamenco | 11 |
| Pa' la orilla | Los Panas | Playero | 11 |
| Polinízame | Los Panas | Playero | 11 |
| Se volteó Guille | Los Panas | Merengue | 11 |
| Caldero | El Catire de la Cuadra | Rap con tambor | 11 |
| Cancha de Honor | Los Repitentes | Ska | 11 |
| Changa de la cuadra | DJ Gavera | Changa | 11 |
| La última y nos vamos | Los de la Maleta | Salsa | 11 |
| La casita del árbol | Los Panas | Reggae | 11 |
| El mea tortugas | Los Panas | Cumbia | 11 |
| Ahí viene Ainury | El Catire de la Cuadra | Reguetón | 23 |
| Dame un batido de níspero, Lolo | Los Panas | Soca | 11 |
| Any, préstame tus copias | Los Repitentes | Reguetón | 11 |
| 16 de diciembre | Los del Dieciséis | Gaita | 11 |
| Gasbarri no contesta | Los Panas | Hip hop | 11 |
| El último Metrobús | Los Repitentes | Pop rock | 11 |
| Le di al balancín | DJ Gavera | Changa | 11 |
| Viernes en la Parroquia | Los de la Maleta | Bachata | 11 |

The songs of the jukebox (`cancion_*.mp3`) were made for this game: the lyrics, the titles, the bands and
the arrangement notes were written here (`tools/audio/rocola/canciones.py`), and the performance, voices
included, was generated locally with the open model ACE-Step 1.5 XL Turbo (MIT licence). The prompts name
only genres, instruments, tempo and years. No existing song, artist or voice was named, quoted, uploaded or
imitated on purpose, and the singers do not exist. Several takes were compared with the Audiobox Aesthetics
model (Meta, CC BY 4.0) and with a local speech recogniser that checked the lyrics. The masters are ours
(`tools/audio/rocola/master.py`).

The theme of the intro (`tema_intro.mp3`) is an instrumental generated the same way and with the same model,
then cut so that its drop falls on the hit (`tools/audio/rocola/intro.py`).

## Voices

The shouted lines (`voz_*.mp3`) were generated with the Fish Audio text-to-speech API, model `s3-pro`,
using four voices from Fish Audio's public voice library. Only the text of each shout was sent to the
service. No voice was created or cloned for this project and no reference audio was uploaded.

| speaker in the manifest | Fish Audio voice id | name in the library | published by | visibility | source | licensed | languages |
|---|---|---|---|---|---|---|---|
| pana1 | `a4d0108b62ed4a05a74ed9132751860c` | Ferran 2.0 | Berry Oso | public | voice_design | false | es |
| pana2 | `37eccc04983644d5af3f51baeb286f7d` | Galinphy | Marcos Navarro | public | voice_design | false | es |
| pana3 | `9dc50fac493c48c8a0ab66d3cc602a43` | moto taxi | Gregorio Suarez | public | voice_design | false | es |
| narrador | `3f251f6dd1804c0c88993fe834d3aeb1` | Locutor 1 Alex | Alexander Colmenares | public | voice_design | false | es |

Visibility, source and the `licensed` flag are quoted as returned by `GET https://api.fish.audio/model/<id>`
on 2026-12-27. `source: voice_design` is the library's label for voices designed from a text description
with Fish Audio's voice-design tool. `licensed: false` means the library does not mark them as licensed
voices; use of the generated audio follows Fish Audio's terms for API output, which is worth a look before
a commercial release.

The clips were edited after generation (trimming, level, a touch of equalisation and saturation) and each
one was checked against its text with a local speech recogniser (`tools/audio/analysis/voices_report.json`).
