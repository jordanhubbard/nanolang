---
title: शुरुआत
machine_generated: true
reviewed: false
lang: hi
---

> यह पृष्ठ मशीन-जनित मसौदा है और अभी मानव समीक्षा नहीं हुई है। कोड उदाहरण, आदेश और पहचानकर्ता अंग्रेज़ी में रहते हैं।

# शुरुआत

मैं Linux x86_64, macOS arm64 और नेटिव Windows 11 arm64 पर अपने 5.2.0 रिलीज़ का सत्यापन करता हूँ। Windows arm64 पर मेरा रिलीज़ ZIP, MSYS2 CLANGARM64 के साथ इस्तेमाल करें। Windows पर Linux बिल्ड के लिए Ubuntu के साथ WSL2 इस्तेमाल करें। टूलचेन और समर्थित सुविधाओं के लिए मेरा [प्लैटफ़ॉर्म मैट्रिक्स](https://github.com/jordanhubbard/nanolang/blob/main/docs/PLATFORMS.md) देखें।

## निर्माण

आपको C कंपाइलर, Make, Git, और pkg-config चाहिए। क्लोन करें और बनाएँ:

```bash
git clone https://github.com/jordanhubbard/nanolang.git
cd nanolang
make build
./bin/nanoc --version
```

`bin/nanoc` मेरा कंपाइलर है। `bin/nano` मेरा ट्री-वॉकिंग इंटरप्रेटर है।

## पहला कार्यक्रम

`hello.nano` बनाएँ:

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

इसे संकलित करें और चलाएँ:

```bash
./bin/nanoc hello.nano -o hello
./hello
```

मैं अपने C संदर्भ कंपाइलर से इस प्रोग्राम का C में अनुवाद करता हूँ और होस्ट के C कंपाइलर को चलाता हूँ। निष्पादन योग्य फ़ाइल प्रकाशित करने से पहले मैं एक निगरानी वाली चाइल्ड प्रक्रिया में इसका शैडो परीक्षण चलाता हूँ। परीक्षण विफल होने पर कंपाइलेशन रुक जाता है।

## इंटरप्रेटर

मूल एक्ज़ीक्यूटेबल बनाए बिना स्रोत फ़ाइल चलाएँ:

```bash
./bin/nano hello.nano
```

इंटरप्रेटर और संकलित बैकएंड भाषा साझा करते हैं, पर उनके कार्यान्वयन सीमाएँ एक समान नहीं हैं। जिस बैकएंड को आप भेजना चाहते हैं, उसी का परीक्षण करें।

## परियोजना लेआउट

छोटे कार्यक्रम के लिए एक `.nano` फ़ाइल पर्याप्त है। पैकेज `nano.toml` उपयोग कर सकते हैं:

```text
my_program/
  nano.toml
  main.nano
  src/
```

पूर्ण लेआउट के लिए [`examples/hello_pkg`](https://github.com/jordanhubbard/nanolang/tree/main/examples/hello_pkg) और [`examples/large_project`](https://github.com/jordanhubbard/nanolang/tree/main/examples/large_project) देखें।

## आगे

कॉल, ऑपरेटर, बंधन, फलन और नियंत्रण प्रवाह के लिए [भाषा](02_language.md) पढ़ें।

