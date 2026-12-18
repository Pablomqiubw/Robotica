# Robotica: Vision Artificial + ABB IRB 120 (ROS, RWS, Ethernet)

Proyecto de la materia **Robotica** - Universidad Catolica Boliviana "San Pablo", Sede Tarija.

- **Docente:** Ing. Bernardo Quiroga
- **Estudiantes:** Pablo Munoz, Oscar Mansilla

Clasificacion de cajas (negra / blanca / indecisa) con camara USB + OpenCV y retiro automatico de la caja negra con un ABB IRB 120 (TCP 5005 + RWS 80, pinza DO7), con gemelo digital en ROS Noetic / RViz.

## Contenido
- `informe/` Informe final (PDF y DOCX)
- `codigo/` Scripts Python y launch de ROS
- `figuras/` Figuras del informe

## Uso rapido
```
python codigo/robot_vision_abb.py --vel 65 --umb-negro 100 --umb-blanco 115
python codigo/robot_vision_abb.py --sin-abb      # prueba sin brazo
```
