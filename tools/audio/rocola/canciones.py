"""Las canciones de la rocola: letra original y como se le pide cada una al modelo.

Todas las letras se escribieron para este juego. Las descripciones hablan de generos,
instrumentos y epoca, nunca de un artista ni de una cancion que ya exista.
"""

COMUN = "professional studio mix, wide stereo, clear intelligible lead vocal, Caribbean Spanish accent"

CANCIONES = {
    # -------------------------------------------------------------- regueton clasico
    "tomate_otra": dict(
        titulo="Tómate otra", quien="Los Panas", genero="Reguetón", emisora="regueton",
        seg=104, bpm=95, tono="A minor",
        pide="2005 classic reggaeton club anthem, hard dembow riddim with punchy kick and snappy snare, plucky synth "
             "hook, deep round sub bass, dramatic string stabs, charismatic male reggaeton singer, crowd gang vocals "
             "shouting the hook, catchy sing-along chorus, energetic street party, " + COMUN,
        letra="""[Intro]
¡Epa, chamo!
La calle está prendida

[Verse 1]
Palo de escoba en la mano, la cuadra me mira
La chapa sale volando y se pone a dar giras
Goleo pidiendo turno, el Gian que se estira
El vecino en el balcón ni pestañea ni respira
Dos strikes en la cuenta, yo sigo tranquilo
Que la chapa viene loca, pero yo tengo estilo

[Chorus]
¡Tómate otra! (¡Tómate otra!)
Que la noche está bonita
¡Tómate otra! (¡Tómate otra!)
Que la chapa resucita
Dale duro, dale duro, pa' que vuele la chapita
Dale duro, dale duro, que la cuadra entera grita

[Verse 2]
Suena el bajo en la maleta, tiembla la ventana
La señora de la esquina baila hasta mañana
Nadie quiere que se acabe, nadie tiene ganas
De dejar esta partida para otra semana

[Chorus]
¡Tómate otra! (¡Tómate otra!)
Que la noche está bonita
¡Tómate otra! (¡Tómate otra!)
Que la chapa resucita
Dale duro, dale duro, pa' que vuele la chapita
Dale duro, dale duro, que la cuadra entera grita

[Outro]
¡Epa, chamo!
¡Tómate otra!"""),
    # -------------------------------------------------------------- regueton con ella al frente
    "la_lenadora": dict(
        titulo="La Leñadora", quien="La Nena de la Bajada", genero="Reguetón", emisora="regueton",
        seg=100, bpm=98, tono="F minor",
        pide="hard hitting 2006 reggaeton perreo, aggressive dembow drums with cracking snare, dark minor synth lead, "
             "heavy sub bass, dramatic orchestral hits, confident female reggaeton singer with attitude, male crowd "
             "shouting the answers, huge chant chorus, club energy, " + COMUN,
        letra="""[Intro]
Mosca, mosca
Que ahí viene

[Verse 1]
Viene por la bajada con el palo en la mano
Los zapatos sin trenza, caminando liviano
La cuadra se aparta, se apagan los radios
Y el que está lanzando se muerde los labios
La gavera está puesta, la raya pintada
Y ella con los ojos no perdona nada

[Chorus]
¡Mosca! Que llegó la Leñadora
¡Mosca! Que le mete a toda hora
Leña, leña, leña (¡leña!)
El que pestañea, sueña
¡Mosca! Que llegó la Leñadora
¡Mosca! Que la chapa sale sola
Leña, leña, leña (¡leña!)
Que la calle es la que enseña

[Verse 2]
Le tiran una curva, la manda pa'l techo
Le tiran una recta, la deja derecho
Le tiran de todo, de frente y de lado
Y el dueño del carro ya salió asustado
Nadie la ha ponchado, nadie la ha parado
Dicen que de niña dormía con el palo

[Chorus]
¡Mosca! Que llegó la Leñadora
¡Mosca! Que le mete a toda hora
Leña, leña, leña (¡leña!)
El que pestañea, sueña
¡Mosca! Que llegó la Leñadora
¡Mosca! Que la chapa sale sola
Leña, leña, leña (¡leña!)
Que la calle es la que enseña

[Outro]
Mosca
¡Leña!"""),
    # -------------------------------------------------------------- regueton con palmas y guitarra
    "regueton_con_flamenco": dict(
        titulo="Reguetón con flamenco", quien="Los Panas", genero="Reguetón flamenco", emisora="regueton",
        seg=104, bpm=94, tono="E minor",
        pide="passionate flamenco reggaeton fusion, fast Spanish nylon guitar runs, flamenco palmas hand claps, cajón "
             "over a dembow beat, deep sub bass, Phrygian melody, emotional male singer with flamenco ornaments, group "
             "olé shouts, sensual danceable groove, very catchy chorus, mid 2000s, " + COMUN,
        letra="""[Intro]
Ay, ay, ay
Palmas, palmas

[Verse 1]
Una guitarra llora en la orilla de la acera
Y el bajo le contesta detrás de la gavera
Tú vienes caminando y la calle se te entrega
A mí se me cae la chapa y el corazón no llega

[Pre-Chorus]
Con la palma y el tacón
Se me sale el corazón

[Chorus]
Reguetón con flamenco
Que me tiene loco ese movimiento
Reguetón con flamenco
Dale lento, lento, lento
Olé, olé, si me miras yo me quedo
Olé, olé, con la chapa entre los dedos
Reguetón con flamenco
Y que se lo lleve el viento

[Verse 2]
Te tiro una curvita con sabor a guitarra
Se dobla en el aire, se escapa y se agarra
La cuadra bate palmas, la noche se alarga
Y el palo de escoba se baila la parranda

[Chorus]
Reguetón con flamenco
Que me tiene loco ese movimiento
Reguetón con flamenco
Dale lento, lento, lento
Olé, olé, si me miras yo me quedo
Olé, olé, con la chapa entre los dedos
Reguetón con flamenco
Y que se lo lleve el viento

[Outro]
Olé, olé
Dale lento"""),
    # -------------------------------------------------------------- playero
    "pa_la_orilla": dict(
        titulo="Pa' la orilla", quien="Los Panas", genero="Playero", emisora="playa",
        seg=108, bpm=96, tono="G major",
        pide="sunny tropical reggaeton beach song, bright ukulele and nylon guitar strums, steel drum melody, marimba, "
             "light dembow groove, warm bass, shakers and congas, breezy happy summer vibe, smooth male singer with "
             "female harmonies in the chorus, whistled hook, very catchy sing-along chorus, major key, " + COMUN,
        letra="""[Intro]
Oh, oh, oh
Con los pies en la arena

[Verse 1]
La cava en la maleta, la ventana abajo
Bajando pa' La Guaira por el mismo atajo
Empanada de cazón y un jugo de parchita
Y en el bolsillo del short llevo la chapita

[Pre-Chorus]
Y si el palo de escoba se viene también
Jugamos en la orilla hasta las seis

[Chorus]
Vámonos pa' la orilla
Que el mar nos está llamando
Una chapa amarilla
Y la brisa soplando
Vámonos pa' la orilla
Que la tarde se va
Si la ola se la lleva
Es jonrón y ya está

[Verse 2]
Un tambor en Choroní, cacao de Chuao
Morrocoy transparente y el coco helado
Tú me tiras la curva, yo te la devuelvo
Y se nos cae el sol de tanto estar volviendo

[Chorus]
Vámonos pa' la orilla
Que el mar nos está llamando
Una chapa amarilla
Y la brisa soplando
Vámonos pa' la orilla
Que la tarde se va
Si la ola se la lleva
Es jonrón y ya está

[Outro]
Oh, oh, oh
Vámonos pa' la orilla"""),
    # -------------------------------------------------------------- playero romantico
    "polinizame": dict(
        titulo="Polinízame", quien="Los Panas", genero="Playero", emisora="playa",
        seg=104, bpm=100, tono="D major",
        pide="romantic tropical beach pop with soft reggaeton groove, bright acoustic guitar, marimba and steel pan "
             "melody, warm bass, congas and shakers, ocean breeze feeling, sweet playful male and female duet, "
             "humming bee hook, irresistible sing-along chorus, sunny major key, mid 2000s, " + COMUN,
        letra="""[Intro]
Zum, zum, zum
Zum, zum, zum

[Verse 1]
Llegaste con la tarde enredada en el pelo
Y yo con mi chapita dando vueltas por el cielo
La brisa de la playa te peinaba con calma
Y tú con esa risa me robaste hasta el alma

[Pre-Chorus]
Zum, zum, zum
Como abeja en la flor
Zum, zum, zum
Dame un poquito de amor

[Chorus]
Polinízame
Que yo soy flor de mayo
Polinízame
Que si me ves, me desmayo
Polinízame
Suavecito, sin apuro
Que contigo en la arena
Hasta ponchado voy seguro

[Verse 2]
Un raspado de colita, dos sillitas en la arena
Se nos moja la toalla y a nadie le da pena
Te enseño a tirar chapa, tú me enseñas a bailar
Y el que pierda la partida le toca cocinar

[Chorus]
Polinízame
Que yo soy flor de mayo
Polinízame
Que si me ves, me desmayo
Polinízame
Suavecito, sin apuro
Que contigo en la arena
Hasta ponchado voy seguro

[Outro]
Zum, zum, zum
Polinízame"""),
    # -------------------------------------------------------------- merengue de calle
    "se_volteo_guille": dict(
        titulo="Se volteó Guille", quien="Los Panas", genero="Merengue", emisora="rumba",
        pronuncia={"Gasbarri": "Gasbárri"},
        seg=100, bpm=150, tono="D minor",
        pide="fast street merengue party song from the early 2000s, tambora and güira groove, bright trumpet and "
             "saxophone riffs, piano montuno, bouncing bass, funny storytelling male merengue singer, loud call and "
             "response gang vocals in the chorus, festive neighborhood party, 150 bpm, " + COMUN,
        letra="""[Intro]
¡Ay, ay, ay!
¿Qué pasó, qué pasó?

[Verse 1]
Guille llegó temprano con la camisa planchada
Pidió que le tiraran la chapa más endiablada
Le metió con tanta fuerza que la cuadra tembló
Dio tres vueltas en el aire y miren cómo cayó

[Chorus]
¡Se volteó Guille! (¡Se volteó!)
¡Llamen a Gasbarri! (¡Por favor!)
¡Se volteó Guille! (¡Se volteó!)
Y a la chapa ni la olió
Si tú lloras, yo lloro
Si tú ríes, río yo
¡Llamen a Gasbarri!
Que Guille se volteó

[Verse 2]
Gasbarri llegó corriendo, nadie sabe de dónde
"¿Dónde está Guille?" pregunta, y la cuadra le responde
"Está debajo del carro, buscando la gavera"
Le dimos otro palito y dio otra vuelta entera

[Chorus]
¡Se volteó Guille! (¡Se volteó!)
¡Llamen a Gasbarri! (¡Por favor!)
¡Se volteó Guille! (¡Se volteó!)
Y a la chapa ni la olió
Si tú lloras, yo lloro
Si tú ríes, río yo
¡Llamen a Gasbarri!
Que Guille se volteó

[Outro]
¡Otra vez, otra vez!
¡Se volteó!"""),
    # -------------------------------------------------------------- caldero
    "caldero": dict(
        titulo="Caldero", quien="El Catire de la Cuadra", genero="Rap con tambor", emisora="esquina",
        seg=100, bpm=92, tono="E minor",
        pide="mid 2000s Caribbean hip hop with Afro-Latin bomba drums, congas and hand percussion, deep rolling bass, "
             "dusty brass stabs, laid back male rapper with a deep warm voice, call and response choir in the chorus, "
             "head-nodding groove, street swagger, " + COMUN,
        letra="""[Intro]
Ajá
Prende el fogón

[Verse 1]
Se prendió el caldero, candela en la acera
Yo no traigo guante, yo traigo gavera
La calle es escuela, de asfalto y de tierra
Y el que la conoce la juega donde sea
Mi abuela me dijo: muchacho, no corras
Que el que corre mucho se come las sobras
Yo espero la mía, la mía no es otra
La chapa que baila, la pongo en la nota

[Chorus]
Candela, candela (¡caldero!)
Se prende la olla en el barrio entero
Candela, candela (¡caldero!)
Repica el tambor y yo llego primero

[Verse 2]
Del cerro a la esquina, la noche es un faro
Me tiran la curva, la miro y la paro
Le meto el palito sin mucho descaro
Y suena la chapa en el techo del carro

[Chorus]
Candela, candela (¡caldero!)
Se prende la olla en el barrio entero
Candela, candela (¡caldero!)
Repica el tambor y yo llego primero

[Outro]
Prende el fogón
¡Caldero!"""),
    # -------------------------------------------------------------- ska universitario
    "cancha_de_honor": dict(
        titulo="Cancha de Honor", quien="Los Repitentes", genero="Ska", emisora="esquina",
        seg=104, bpm=160, tono="C major",
        pide="upbeat Latin ska rock from the early 2000s, university band, offbeat clean guitar upstrokes, walking "
             "bass, punchy trumpet, trombone and saxophone section, energetic live drums, young male lead singer, big "
             "friends choir in the chorus, feel-good nostalgic friendship anthem, " + COMUN,
        letra="""[Intro]

[Verse 1]
Cuatro panas en la grama, un cuaderno sin abrir
El examen es mañana y nadie se quiere ir
Las guacamayas pasan gritando sobre el Reloj
Uno saca una chapita, otro el palo lo buscó

[Chorus]
¡Vamos pa' Cancha de Honor!
Que la tarde se nos va
¡Vamos pa' Cancha de Honor!
Que el profesor no vendrá
Y después, tranqui, tranqui
A la Parroquia a tomar
Que la vida es este rato
Y lo vamos a jugar

[Verse 2]
Suena un carro en la bajada con la música a estallar
Una doña en la parada se nos pone a bailar
La materia de Petróleo la repito en abril
Pero un batazo como este no lo cambio ni por mil

[Chorus]
¡Vamos pa' Cancha de Honor!
Que la tarde se nos va
¡Vamos pa' Cancha de Honor!
Que el profesor no vendrá
Y después, tranqui, tranqui
A la Parroquia a tomar
Que la vida es este rato
Y lo vamos a jugar

[Outro]
¡Vamos pa' Cancha de Honor!"""),
    # -------------------------------------------------------------- changa tuki
    "changa_de_la_cuadra": dict(
        titulo="Changa de la cuadra", quien="DJ Gavera", genero="Changa", emisora="changa",
        seg=92, bpm=138, tono="F minor",
        pide="Venezuelan raptor house, changa tuki, Caracas street rave 2004, 138 bpm, hard bouncing tribal house "
             "drums, distorted acid synth riff, pitched vocal chops, whistles and sirens, hypnotic energetic dance "
             "track, short shouted crowd chants, professional club mix, wide stereo",
        letra="""[Intro]

[Build]
¡Dale, dale, dale!

[Drop]
¡Epa, chamo!
¡Epa, chamo!

[Break]
Sube el volumen
Que tiemble la pared

[Build]
Uno, dos, tres

[Drop]
¡Mueve los pies!
¡Mueve los pies!

[Outro]"""),
    # -------------------------------------------------------------- salsa baul
    "la_ultima_y_nos_vamos": dict(
        titulo="La última y nos vamos", quien="Los de la Maleta", genero="Salsa", emisora="rumba",
        seg=112, bpm=92, tono="C minor",
        pide="romantic Latin salsa like the ones played from a car trunk in the nineties, piano montuno, congas, "
             "timbales and cowbell, warm trombone section, walking tumbao bass, passionate male sonero, coro call and "
             "response, nostalgic end of the night with friends, " + COMUN,
        letra="""[Intro]

[Verse 1]
Ya el señor de los perros apagó la candela
Y en la acera quedamos los que siempre se quedan
Una gavera vacía, una luna prestada
Y una chapa en el suelo que no dice nada

[Chorus]
La última y nos vamos (la última y nos vamos)
Eso dijimos ayer
La última y nos vamos (la última y nos vamos)
Y nos dio el amanecer
Que si tú lloras, yo lloro
Que si tú cantas, también
La última y nos vamos
Y volvemos a caer

[Verse 2]
Que se queden las llaves, que se quede la prisa
Que esta noche la pago con abrazo y con risa
Si mañana preguntan dónde fue que dormí
Diles que con mis panas, que me busquen aquí

[Chorus]
La última y nos vamos (la última y nos vamos)
Eso dijimos ayer
La última y nos vamos (la última y nos vamos)
Y nos dio el amanecer
Que si tú lloras, yo lloro
Que si tú cantas, también
La última y nos vamos
Y volvemos a caer

[Outro]
La última y nos vamos"""),
}
