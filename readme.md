# AR Hand Object

<img width="1920" height="1080" alt="1" src="https://github.com/user-attachments/assets/d96f8523-fe9f-40b9-a8b7-06778b5e9202" />

<img width="1920" height="1080" alt="2" src="https://github.com/user-attachments/assets/30008810-de1b-4a31-b553-716168261b0e" />





Proyecto interactivo desarrollado en Python que utiliza visión por computadora para controlar objetos visuales en tiempo real mediante gestos de la mano.

La aplicación detecta las manos con la cámara web y permite manipular un objeto en pantalla usando gestos como pellizco y puño. El objetivo del proyecto fue experimentar con interacción gestual, realidad aumentada simple y efectos visuales en vivo.

## Funcionalidades

- Detección de manos en tiempo real.
- Control del objeto mediante pellizco.
- Movimiento del objeto con una mano.
- Control entre dos manos para mover y escalar el objeto.
- Cambio entre cubo y bola mediante gesto de puño.
- Uso de assets PNG con transparencia.
- Renderizado sobre cámara en vivo.
- Física simple: flotación, agarre, suavizado y movimiento interactivo.

## Tecnologías utilizadas

- Python
- OpenCV
- MediaPipe
- NumPy

## Instalación

Crear un entorno virtual:

python3.12 -m venv .venv  
source .venv/bin/activate

Instalar dependencias:

pip install opencv-python mediapipe numpy

Ejecutar el proyecto:

python ar_hand_cube_v2.py

## Controles

- Pellizco con una mano: agarrar y mover el objeto.
- Dos manos alrededor del objeto: controlarlo entre ambas.
- Dos pellizcos: ajustar el tamaño.
- Puño cerrado: alternar entre cubo y bola.
- R: resetear objeto al centro.
- Q / ESC: salir.

## Assets

El proyecto utiliza imágenes PNG transparentes para representar los objetos visuales.

Archivos necesarios:

- cube_asset_transparent_512.png
- sphere_asset_transparent_512.png

Estos archivos deben estar en la misma carpeta que el script principal.

## Objetivo del proyecto

Este proyecto fue creado como una práctica de visión por computadora e interacción en tiempo real, combinando detección de manos, gestos y elementos visuales para construir una experiencia interactiva tipo realidad aumentada.

## Autor

Desarrollado por Joaquín González.
