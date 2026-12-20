---
title: Premiers pas
machine_generated: true
reviewed: false
lang: fr
---

> Cette page est un brouillon généré par machine et n'a pas encore de relecture humaine. Les exemples de code, les commandes et les identifiants restent en anglais.

# Premiers pas

Je qualifie ma version 5.2.0 sur Linux x86_64, macOS arm64 et Windows 11 arm64 en natif. Sur Windows arm64, utilisez mon ZIP de publication avec MSYS2 CLANGARM64. Pour utiliser ma version Linux sous Windows, utilisez WSL2 avec Ubuntu. Consultez ma [matrice des plateformes](https://github.com/jordanhubbard/nanolang/blob/main/docs/PLATFORMS.md) pour connaître les outils et fonctionnalités pris en charge.

## Compilation

Il te faut un compilateur C, Make, Git et pkg-config. Clone et construis :

```bash
git clone https://github.com/jordanhubbard/nanolang.git
cd nanolang
make build
./bin/nanoc --version
```

`bin/nanoc` est mon compilateur. `bin/nano` est mon interpréteur qui parcourt l'arbre.

## Premier programme

Crée `hello.nano` :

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

Compile-le et exécute-le :

```bash
./bin/nanoc hello.nano -o hello
./hello
```

Avec mon compilateur de référence en C, je traduis ce programme en C et j’invoque le compilateur C du système hôte. J’exécute son test shadow dans un processus enfant supervisé avant de publier l’exécutable. Un échec du test arrête la compilation.

## Interpréteur

Exécute un fichier source sans produire d'exécutable natif :

```bash
./bin/nano hello.nano
```

L'interpréteur et le backend compilé partagent le langage, mais n'ont pas les mêmes frontières d'implémentation. Teste le backend que tu comptes livrer.

## Disposition du projet

Pour un petit programme, un fichier `.nano` suffit. Les paquets peuvent utiliser `nano.toml` :

```text
my_program/
  nano.toml
  main.nano
  src/
```

Voir [`examples/hello_pkg`](https://github.com/jordanhubbard/nanolang/tree/main/examples/hello_pkg) et [`examples/large_project`](https://github.com/jordanhubbard/nanolang/tree/main/examples/large_project) pour des dispositions complètes.

## Suite

Lis [Langage](02_language.md) pour les appels, les opérateurs, les liaisons, les fonctions et le flot de contrôle.

