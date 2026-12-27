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
    # -------------------------------------------------------------- reggae
    "la_casita_del_arbol": dict(
        titulo="La casita del árbol", quien="Los Panas", genero="Reggae", emisora="playa",
        seg=108, bpm=84, tono="G major",
        pide="sunny feel-good roots reggae with pop hooks, offbeat skank guitar, warm round bass, bubbling organ, one "
             "drop drums, acoustic guitar, melodica melody, friendly male lead singer with a choir of friends in the "
             "chorus, whistled hook, nostalgic childhood summer afternoon, very catchy sing-along chorus, early 2000s, " + COMUN,
        letra="""[Intro]
Oh, oh, oh
Sube, sube

[Verse 1]
Con tres tablas y un mecate hicimos un palacio
Arriba de la mata, donde el tiempo va despacio
La clave pa' subir era un silbido y una seña
Y el que traía galletas era el dueño de la peña

[Pre-Chorus]
Y si llamaban a comer
Nadie quería bajar

[Chorus]
En la casita del árbol
Nadie nos puede encontrar
En la casita del árbol
Nos vamos a quedar
Una chapa es un tesoro
Y la rama es un balcón
En la casita del árbol
Cabe todo el corazón

[Verse 2]
Pasaron muchos años y la mata sigue en pie
La tabla que se mueve es la misma de ayer
Subimos con cuidado, que ya pesa la edad
Pero arriba con los panas nadie tiene que bajar

[Chorus]
En la casita del árbol
Nadie nos puede encontrar
En la casita del árbol
Nos vamos a quedar
Una chapa es un tesoro
Y la rama es un balcón
En la casita del árbol
Cabe todo el corazón

[Outro]
Oh, oh, oh
Sube, sube"""),
    # -------------------------------------------------------------- cumbia
    "el_mea_tortugas": dict(
        titulo="El mea tortugas", quien="Los Panas", genero="Cumbia", emisora="rumba",
        seg=100, bpm=98, tono="A minor",
        pide="funny tropical cumbia party song, catchy accordion hook, gaita flutes, güira and tambora, congas, "
             "bouncing bass, bright brass hits, comedic storytelling male singer with a smile in his voice, loud "
             "friends answering in the chorus, beach bonfire party, very catchy silly chorus, mid 2000s, " + COMUN,
        letra="""[Intro]
¡Ay, ay, ay!
¿Y esa piedra se movió?

[Verse 1]
Noche de luna en la playa, la fogata y la guitarra
El más alegre del grupo se perdió por unas matas
Se arrimó a una piedra grande, suspiró y se alivió
Y la piedra abrió los ojos, lo miró y caminó

[Chorus]
¡El mea tortugas! (¡Qué pena me da!)
¡El mea tortugas! (¡La mandó a bañar!)
Pobrecita la tortuga
Que salía a pasear
¡El mea tortugas! (¡Qué pena me da!)
Y se tuvo que mudar

[Verse 2]
Ahora llega a la playa y se esconde hasta el cangrejo
La gaviota da la vuelta y el pelícano va lejos
Él les jura que era oscuro, que en verdad no la miró
Y del fondo de la arena una voz le contestó

[Chorus]
¡El mea tortugas! (¡Qué pena me da!)
¡El mea tortugas! (¡La mandó a bañar!)
Pobrecita la tortuga
Que salía a pasear
¡El mea tortugas! (¡Qué pena me da!)
Y se tuvo que mudar

[Outro]
¡Esa piedra se movió!
¡El mea tortugas!"""),
    # -------------------------------------------------------------- regueton de entrada
    "ahi_viene_ainury": dict(
        titulo="Ahí viene Ainury", quien="El Catire de la Cuadra", genero="Reguetón", emisora="regueton",
        pronuncia={"Ainury": "Ainuri"},
        seg=100, bpm=97, tono="D minor",
        pide="2006 feel-good reggaeton dance anthem, bright brass stabs and plucky synth hook, hard dembow drums, hand "
             "claps, deep sub bass, party whistles, charismatic male reggaeton singer, crowd shouting a name in the "
             "chorus, joyful entrance of the queen of the party, irresistible chant chorus, " + COMUN,
        letra="""[Intro]
¡Abran paso!
¡Abran paso!

[Verse 1]
Se escucha una risa bajando la escalera
Se enderezan los panas, se acomoda la acera
El que estaba sentado ya se puso de pie
Y el que no sabe bailar se agarró de la pared
Trae la luna prendida, trae la noche en la mano
Y hasta el señor del kiosco la saluda bailando

[Chorus]
¡Ahí viene Ainury! (¡Ainury!)
Que se prenda la calle
¡Ahí viene Ainury! (¡Ainury!)
Que no se siente nadie
Súbelo, súbelo, súbelo al parlante
Que si llega Ainury, la fiesta es pa' adelante

[Verse 2]
Le ponen un merengue, le ponen un tambor
Le ponen lo que sea y lo baila mejor
Dos pasos y una vuelta, la cuadra la copió
Y hasta el palo de escoba con ella se paró

[Chorus]
¡Ahí viene Ainury! (¡Ainury!)
Que se prenda la calle
¡Ahí viene Ainury! (¡Ainury!)
Que no se siente nadie
Súbelo, súbelo, súbelo al parlante
Que si llega Ainury, la fiesta es pa' adelante

[Outro]
¡Abran paso!
¡Que ahí viene Ainury!"""),
    # -------------------------------------------------------------- soca de kiosco
    "batido_de_nispero": dict(
        titulo="Dame un batido de níspero, Lolo", quien="Los Panas", genero="Soca", emisora="playa",
        seg=100, bpm=132, tono="F major",
        pide="joyful beach soca merengue, bright steel drums and brass, fast shakers and tambora, bouncing bass, funky "
             "clean guitar, playful male singer ordering at a juice stand, friends choir answering, super catchy "
             "summer chorus, sunny major key, early 2000s, " + COMUN,
        letra="""[Intro]
¡Lolo!
¿Qué hay pa' tomar?

[Verse 1]
Treinta y pico a la sombra, se derrite la acera
Vengo de jugar chapitas con la lengua por fuera
El kiosco de Lolo tiene cola hasta el mar
Y él con la licuadora no para de bailar
Me ofrece de lechosa, me ofrece de melón
Yo le digo: mira, Lolo, ponme mucha atención

[Chorus]
¡Dame un batido de níspero, Lolo!
Con hielo y con sabor
¡Dame un batido de níspero, Lolo!
Que me mata el calor
Ni parchita, ni guayaba
Ni patilla, ni limón
¡Dame un batido de níspero, Lolo!
Grandote, por favor

[Verse 2]
Le echa leche, le echa hielo, un toquito de canela
La licuadora canta y la cola se menea
Me lo tomo de un trago, se me enfría el corazón
Y le digo: mira, Lolo, sírveme otro, por favor

[Chorus]
¡Dame un batido de níspero, Lolo!
Con hielo y con sabor
¡Dame un batido de níspero, Lolo!
Que me mata el calor
Ni parchita, ni guayaba
Ni patilla, ni limón
¡Dame un batido de níspero, Lolo!
Grandote, por favor

[Outro]
¡Lolo!
¡Dame otro!"""),
    # -------------------------------------------------------------- regueton de parcial
    "any_prestame_tus_copias": dict(
        titulo="Any, préstame tus copias", quien="Los Repitentes", genero="Reguetón", emisora="regueton",
        pronuncia={"Any": "Ani"},
        seg=108, bpm=93, tono="B minor",
        pide="funny and charming 2005 reggaeton, playful pizzicato synth melody, bouncy dembow, finger snaps, deep "
             "bass, male singer begging with humor, female singer answering with attitude in the second verse, friends "
             "choir in the chorus, very catchy sing-along hook, university campus party, " + COMUN,
        letra="""[Intro]
Any, Any
Contéstame, por favor

[Verse 1]
Son las once de la noche y el parcial es a las siete
Tengo el cuaderno en blanco y me duele hasta el copete
Tú tienes la guía completa, subrayada en tres colores
Y yo una chapa en el bolsillo y quinientas distracciones
Te juro por la gavera que esta es la última vez
Que yo paso la materia aunque sea con un diez

[Chorus]
Any, préstame tus copias
Que mañana te las doy
Any, préstame tus copias
Que perdido es como estoy
Tú que siempre sacas veinte
Yo que siempre llego tarde
Any, préstame tus copias
Y te brindo un con leche grande

[Verse 2]
Eso mismo me dijiste el semestre pasado
Me devolviste la guía con un vaso derramado
Le faltaba la portada, le sobraba papelón
Y en la página nueve dibujaste un corazón

[Chorus]
Any, préstame tus copias
Que mañana te las doy
Any, préstame tus copias
Que perdido es como estoy
Tú que siempre sacas veinte
Yo que siempre llego tarde
Any, préstame tus copias
Y te brindo un con leche grande

[Outro]
Any, Any
¡Aunque sea la primera hoja!"""),
    # -------------------------------------------------------------- gaita
    "dieciseis_de_diciembre": dict(
        titulo="16 de diciembre", quien="Los del Dieciséis", genero="Gaita", emisora="rumba",
        pronuncia={"Any": "Ani"},
        seg=108, bpm=118, tono="G minor", compas="6",
        pide="festive Venezuelan gaita zuliana Christmas party song in 6/8, furruco friction drum, cuatro strumming, "
             "charrasca and maracas, tambora drums, bright piano and brass, emotional male lead singer, big family "
             "choir in the chorus, nostalgic and joyful December night, modern early 2000s production, " + COMUN,
        letra="""[Intro]
¡Diciembre!
¡Que suene la gaita!

[Verse 1]
La ciudad olía a pino, a hallaca y pan de jamón
Un cohete en la esquina, la gaita en el corazón
Íbamos los tres riendo por la calle del farol
Y lo que pasó esa noche no lo sabe sino Dios

[Chorus]
Dieciséis de diciembre
Jamás se nos va a olvidar
A Leo y a mí, Any
Nadie nos lo va a quitar
Dieciséis de diciembre
Que lo vuelvan a cantar
Si preguntan qué pasó
Nos miramos y a gozar

[Verse 2]
Cada año por la fecha suena el mismo timbrazo
Leo llega con el cuatro, tú le abres con un abrazo
Levantamos la copita, nadie dice la razón
Que hay noches que se guardan dobladitas en el corazón

[Chorus]
Dieciséis de diciembre
Jamás se nos va a olvidar
A Leo y a mí, Any
Nadie nos lo va a quitar
Dieciséis de diciembre
Que lo vuelvan a cantar
Si preguntan qué pasó
Nos miramos y a gozar

[Outro]
¡Dieciséis de diciembre!
¡Que suene la gaita!"""),
    # -------------------------------------------------------------- rap de telefono
    "gasbarri_no_contesta": dict(
        titulo="Gasbarri no contesta", quien="Los Panas", genero="Hip hop", emisora="esquina",
        pronuncia={"Gasbarri": "Gasbárri"},
        seg=100, bpm=94, tono="E minor",
        pide="funny early 2000s Latin hip hop party track, vintage cell phone ringtone melody, boom bap drums with "
             "congas, funky bass line, scratch hooks, two male rappers trading lines with humor, big crowd shouting "
             "the chorus, comedic neighborhood story, head nodding groove, " + COMUN,
        letra="""[Intro]
Tu, tu, tu
¡No contesta!

[Verse 1]
Se nos acabó el hielo, se nos fue la luz
El carro no prende y el que empuja eres tú
Nos falta un jugador, se partió la escoba
Se cayó la gavera y la chapa está rota
La cuadra está en silencio, nadie sabe qué hacer
Y una sola voz grita: hay que llamarlo a él

[Chorus]
¡Llamen a Gasbarri! (¡Gasbarri!)
Gasbarri no contesta
¡Llamen a Gasbarri! (¡Gasbarri!)
Que se acaba la fiesta
Suena, suena, suena
Y el hombre no contesta
¡Llamen a Gasbarri!
Que él sabe la respuesta

[Verse 2]
Le mandé un mensajito, le dejé una perdida
Le grité por la ventana, le toqué la bocina
Mi tía lo vio en Baruta, mi prima en el mercado
Uno dice está durmiendo y otro está enamorado
Y a las tres de la mañana, cuando todo se arregló
Suena el teléfono y dice: ¿quién fue el que me llamó?

[Chorus]
¡Llamen a Gasbarri! (¡Gasbarri!)
Gasbarri no contesta
¡Llamen a Gasbarri! (¡Gasbarri!)
Que se acaba la fiesta
Suena, suena, suena
Y el hombre no contesta
¡Llamen a Gasbarri!
Que él sabe la respuesta

[Outro]
¿Aló?
¡Llegó Gasbarri!"""),
    # -------------------------------------------------------------- pop rock
    "el_ultimo_metrobus": dict(
        titulo="El último Metrobús", quien="Los Repitentes", genero="Pop rock", emisora="esquina",
        pronuncia={"Metrobús": "metro bús"},
        seg=108, bpm=124, tono="A major",
        pide="early 2000s Latin pop rock radio hit, jangly electric guitars, driving drums, warm bass, hammond organ, "
             "emotional young male singer, soaring anthemic chorus with friends choir, city at night, romantic and "
             "nostalgic, " + COMUN,
        letra="""[Intro]

[Verse 1]
Plaza Venezuela, las once menos tres
Corriendo la escalera con el mundo al revés
El bulto en una mano, en la otra un palo viejo
Y tú junto a la puerta, mirándote al espejo

[Pre-Chorus]
Se cerraron las puertas
Y se me abrió a mí el cielo

[Chorus]
En el último Metrobús
Me enamoré de ti
Dos asientos y una luz
Y una noche sin fin
Que no llegue la parada
Que no cambie la luz
Que me lleve hasta mañana
El último Metrobús

[Verse 2]
Hablamos de la lluvia, hablamos de Baruta
Del precio de la empanada, de mi mala conducta
Te di mi chapa de suerte, me diste tu papel
Con seis números borrosos que no pude leer

[Chorus]
En el último Metrobús
Me enamoré de ti
Dos asientos y una luz
Y una noche sin fin
Que no llegue la parada
Que no cambie la luz
Que me lleve hasta mañana
El último Metrobús

[Outro]
Que me lleve hasta mañana"""),
    # -------------------------------------------------------------- changa del balancin
    "le_di_al_balancin": dict(
        titulo="Le di al balancín", quien="DJ Gavera", genero="Changa", emisora="changa",
        seg=92, bpm=140, tono="G minor",
        pide="Venezuelan raptor house, changa tuki, Caracas street rave 2005, 140 bpm, pounding tribal house drums, "
             "metallic clanking percussion, rising siren synth, distorted acid bass, short shouted crowd chants, huge "
             "drop, hypnotic energetic dance track, professional club mix, wide stereo",
        letra="""[Intro]

[Build]
Viene la chapa
Viene la chapa

[Drop]
¡Le di al balancín!
¡Le di al balancín!

[Break]
Petróleo, petróleo
Que llueva petróleo

[Build]
Sube, sube, sube

[Drop]
¡Que reviente el pozo!
¡Que reviente el pozo!

[Outro]"""),
    # -------------------------------------------------------------- bachata
    "viernes_en_la_parroquia": dict(
        titulo="Viernes en la Parroquia", quien="Los de la Maleta", genero="Bachata", emisora="rumba",
        seg=108, bpm=126, tono="A minor",
        pide="romantic modern bachata from the mid 2000s, bright requinto guitar arpeggios, bongos and güira, smooth "
             "bass, tender male tenor voice with soft female answers, nostalgic Friday night street party with car "
             "stereos, heartfelt catchy chorus, " + COMUN,
        letra="""[Intro]
Ay, amor
Es viernes

[Verse 1]
Veinte carros en fila con la maleta abierta
Veinte canciones juntas y ninguna concuerda
Pero tú vas pasando con tu vaso en la mano
Y los veinte parlantes se me quedan callados

[Chorus]
Viernes en la Parroquia
Baila conmigo una más
Que la luz de los faros
No nos va a delatar
Viernes en la Parroquia
No te vayas todavía
Que la noche es prestada
Y yo te presto la mía

[Verse 2]
El señor de los perros ya nos sabe los nombres
Dos con todo, me dice, que el amor no se esconde
Se empañó la ventana, se acabó la gasolina
Y yo rezando bajito que no llegue tu amiga

[Chorus]
Viernes en la Parroquia
Baila conmigo una más
Que la luz de los faros
No nos va a delatar
Viernes en la Parroquia
No te vayas todavía
Que la noche es prestada
Y yo te presto la mía

[Outro]
No te vayas todavía
Es viernes"""),
}
