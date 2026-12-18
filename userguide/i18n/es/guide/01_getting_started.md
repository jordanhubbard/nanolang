---
title: Primeros pasos
machine_generated: true
reviewed: false
lang: es
---

> Esta página es un borrador generado por máquina y aún no tiene revisión humana. Los ejemplos de código, las órdenes y los identificadores siguen en inglés.

# Primeros pasos

Construyo en Linux y macOS. Mis plataformas de publicación para 5.2.0 son Linux x86_64, macOS arm64 y Windows arm64, pero todavía no construyo de forma nativa en Windows (#1685), así que los usuarios de Windows deben usar WSL2. La [matriz de plataformas](https://github.com/jordanhubbard/nanolang/blob/main/docs/PLATFORMS.md) tiene los detalles.

## Compilación

Necesitas un compilador C, Make, Git y pkg-config. Clona y construye:

```bash
git clone https://github.com/jordanhubbard/nanolang.git
cd nanolang
make build
./bin/nanoc --version
```

`bin/nanoc` es mi compilador. `bin/nano` es mi intérprete que recorre el árbol.

## Primer programa

Crea `hello.nano`:

<!--nl-snippet {"name":"refresh_getting_started_hello","check":true,"expect_stdout":"Hello, World!\n"}-->
```nano
fn main() -> int {
    (println "Hello, World!")
    return 0
}

shadow main {
    assert (== (main) 0)
}
```

Compílalo y ejecútalo:

```bash
./bin/nanoc hello.nano -o hello
./hello
```

Transpilo este programa a C e invoco el compilador C del anfitrión. Las sombras se ejecutan mientras compilo; el programa resultante luego ejecuta su arnés de sombras generado como parte del arranque. Una sombra fallida detiene el proceso.

## Intérprete

Ejecuta un archivo fuente sin producir un ejecutable nativo:

```bash
./bin/nano hello.nano
```

El intérprete y el backend compilado comparten el lenguaje, pero no tienen los mismos límites de implementación. Prueba el backend que pretendes entregar.

## Disposición del proyecto

Para un programa pequeño, un archivo `.nano` basta. Los paquetes pueden usar `nano.toml`:

```text
my_program/
  nano.toml
  main.nano
  src/
```

Consulta [`examples/hello_pkg`](https://github.com/jordanhubbard/nanolang/tree/main/examples/hello_pkg) y [`examples/large_project`](https://github.com/jordanhubbard/nanolang/tree/main/examples/large_project) para disposiciones completas.

## Siguiente

Lee [Lenguaje](02_language.md) para llamadas, operadores, enlaces, funciones y flujo de control.

