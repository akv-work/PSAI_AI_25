from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import letters_lab5 as lab

ROOT=Path(__file__).resolve().parent
REF=ROOT/'qa/reference_lab4.docx'
QUESTIONS=[
 'Какие две буквы Вашего набора сеть путает чаще всего? Укажите клетки перекрытия и номера ошибочно классифицированных экземпляров. Согласуется ли это с тем, как Вы отличаете буквы на листе?',
 'Как число скрытых нейронов H влияет на скорость обучения и точность? Какое наименьшее H не уступает остальным? Можно ли по 9 тестовым примерам уверенно различить конфигурации?',
 'Почему на выходе используется softmax с кросс-энтропией, а не независимые сигмоиды с MSE или BCE?',
 'Что показал график accuracy от числа испорченных клеток m? Когда accuracy ниже 80 % и какая буква самая хрупкая? Почему падение нелинейно?',
 'Что изображают карты весов скрытых нейронов? Найден ли нейрон, чувствительный к конкретной букве? Укажите номер, клетки и знаки выходных весов.',
 'К какому классу отнесена чужая буква и с какой вероятностью? Почему softmax не отвечает «не знаю», что даёт порог отказа и какова цена отвергнутых верных примеров?',
 'Как изменилась accuracy на чужом почерке? Что это говорит об обобщении сети по 21 примеру одного человека? Какие меры помогли бы и какую проверить первой?'
]


def fmt(v,digits=4):
    return 'не определено' if v is None else f'{v:.{digits}f}'


def pct(v):return 'не определено' if v is None else f'{v*100:.2f} %'


def answers(res):
    theory=[
      'Пары путаницы определяются по внедиагональным элементам матриц ошибок отдельно на своём тесте и чужом почерке. '
      'Клетки нумеруются с единицы: строка 1–7, столбец 1–5. Совпадение закрашенных клеток объясняет сходство, '
      'но само по себе не доказывает причину решения сети: нужно также изучать различающие клетки и веса. '
      'Сравнение с собственным восприятием требует просмотра настоящих фотографий.',
      'Для H = 2, 3, 6 сеть содержит 39H + 3 параметра: соответственно 81, 120 и 237. '
      'Увеличение H повышает выразительность, но не гарантирует улучшения тестовой точности и скорости; '
      'скорость следует сравнивать по сериям seed. В одном тесте всего 9 объектов, поэтому одна ошибка меняет '
      'accuracy на 11.11 процентного пункта. Пять seed проверяют устойчивость обучения, но не заменяют новые '
      'независимые рукописные тестовые данные.',
      'М, А и Р — взаимоисключающие классы: каждый объект имеет одну правильную метку. Softmax преобразует '
      'три логита в положительные вероятности с суммой 1. Кросс-энтропия −ln p истинного класса соответствует '
      'этой постановке. Производная по логитам равна p − y, что даёт сильный сигнал исправления уверенно '
      'неверных ответов. Независимые сигмоиды с BCE естественны для нескольких одновременно допустимых '
      'меток и не обеспечивают сумму 1. MSE с сигмоидой дополнительно умножает выходной градиент на '
      'p(1−p) и может замедлять обучение в насыщении.',
      'Порог определяется как первое проверенное m, при котором средняя accuracy строго меньше 80 %, '
      'включая m = 0. Для каждого m используется 50 зашумлений каждого из 9 примеров, то есть 450 ответов '
      '(150 на класс). Инвертируются ровно m разных клеток. Хрупкость зависит от запаса до границы решения '
      'и расположения важных клеток, а не только от среднего расстояния Хэмминга. Падение может быть '
      'нелинейным: несколько изменений ещё не пересекают границу, а следующая инверсия резко меняет класс. '
      'Из-за случайных зашумлений эмпирическая кривая не обязана быть строго монотонной.',
      'Карта 7×5 показывает входные веса одного скрытого нейрона. Положительный вес повышает его '
      'взвешенную сумму при закрашенной клетке, отрицательный снижает. Затем сигмоида и выходные веса '
      'определяют влияние на классы. Если в обозначениях задания v(k,j) идёт от скрытого j к выходу k, '
      'то в программе это W2[j,k]. Общий сдвиг трёх логитов не меняет softmax, поэтому полезнее сравнивать '
      'выходной вес с его средним по классам и проверять среднюю активность нейрона на каждой букве. '
      'Высокий входной вес не означает отдельный детектор буквы: представление может быть распределённым.',
      'Softmax распределяет всю вероятность между известными классами даже для неизвестного символа. '
      'Правило max p < 0.6 вводит ответ «не распознано», но не гарантирует обнаружение всех чужих букв: '
      'на неизвестном входе сеть тоже может быть уверенной. При max p = 0.6 объект принимается. Цена отказа '
      'измеряется числом отвергнутых объектов, которые без порога были бы классифицированы верно, и их '
      'долей среди всех исходно верных объектов. Для неизвестной буквы ни один из М/А/Р не является верным '
      'классом: успешное отклонение и accuracy известных классов — разные показатели.',
      'Снижение accuracy на чужом почерке указывает на сдвиг распределения: модель могла выучить '
      'особенности одного автора. Шесть чужих объектов дают шаг accuracy 16.67 процентного пункта, '
      'поэтому выводы ограничены малым объёмом теста. Первой проверила бы аугментацию сдвигами на '
      'одну клетку только обучающих экземпляров с сохранением читаемости. Затем — больше авторов и '
      'экземпляров, L2-регуляризацию и раннюю остановку по отдельной валидационной части. Ни свой тест, '
      'ни чужой почерк не следует включать в обучение или использовать для подбора параметров без '
      'отдельного финального теста.'
    ]
    if not res:
        return [t+(' Фактический ответ по собственным буквам будет добавлен после ручной оцифровки и запуска экспериментов.' if i!=2 else '') for i,t in enumerate(theory)]
    details=res['confusion_details']
    emp=[]
    if details:
        a=[]
        for source in ('test','peer'):
            subset=[v for v in details if v['source']==source]
            if not subset:continue
            counts={}
            for v in subset:
                pair='/'.join(sorted((v['true'],v['pred'])));counts[pair]=counts.get(pair,0)+1
            a.append(f'{source}: пары ошибок {counts}.')
            for v in subset:
                a.append(f"{v['true']} №{v['id'][1]} → {v['pred']}; совпадающие закрашенные клетки с ближайшим обучающим экземпляром ошибочного класса: {v['overlap_cells']}.")
        emp.append(' '.join(a))
    else:emp.append('На доступных тестах ошибок не обнаружено; по этим данным выделить наиболее путаемую пару нельзя.')
    hs=[]
    for h in (2,3,6):
        rows=[v for v in res['runs'] if v['H']==h]
        hs.append(f"H={h}: средние эпохи {sum(v['epochs'] for v in rows)/5:.1f}, средняя accuracy {pct(sum(v['test']['accuracy'] for v in rows)/5)}")
    best=max(sum(v['test']['accuracy'] for v in res['runs'] if v['H']==h)/5 for h in (2,3,6))
    smallest=min(h for h in (2,3,6) if abs(sum(v['test']['accuracy'] for v in res['runs'] if v['H']==h)/5-best)<1e-12)
    emp.append('; '.join(hs)+f'. Наименьшее H с максимальной средней тестовой accuracy среди проверенных — {smallest}; выбор описательный, не доказательство превосходства.')
    emp.append('')
    m=res['noise']['first_below_80']
    emp.append(('Средняя accuracy не опустилась ниже 80 % при m=0…10.' if m is None else f'Первое m с общей accuracy <80 %: {m}.')+
               ' Первые пороги по М, А, Р: '+str(res['noise']['first_by_class'])+'; None — порог не достигнут.')
    a=[]
    for v in res['weights']:
        a.append(f"Нейрон {v['neuron']}: максимальная средняя активность на {v['most_active_letter']}; относительное усиление логита {v['promoted_letter']}; "
                 f"v(М,А,Р)={v['output_weights']}; клетки {v['top_cells']}.")
    emp.append(' '.join(a))
    u=res.get('unknown')
    emp.append((f"Чужая буква отнесена к {lab.LETTERS[u['pred'][0]]}, уверенность {pct(u['confidence'][0])}; "
                f"отвергнута: {bool(u['rejected'])}." if u else 'Посторонняя буква ещё не предоставлена.')+
               f" На своём тесте отвергнуто {res['base']['test']['rejected']}, из них исходно верных {res['base']['test']['rejected_would_be_correct']}; "
               f"потеря среди исходно верных {pct(res['base']['test']['rejected_correct_share_all_correct'])}.")
    peer=res.get('peer')
    emp.append((f"Свой тест: {pct(res['base']['test']['accuracy'])}; чужой почерк: {pct(peer['accuracy'])}; "
                f"разница {(peer['accuracy']-res['base']['test']['accuracy'])*100:+.2f} п.п." if peer else 'Чужой почерк ещё не предоставлен, сравнение пока невозможно.'))
    return [emp[i]+' '+theory[i] for i in range(7)]


class Writer:
    def __init__(self, cover=False):
        self.d=Document(REF)
        body=self.d.element.body
        children=list(body)
        # Сохраняются реальные элементы титульника и геометрия раздела образца.
        keep={id(p._p) for p in self.d.paragraphs[:41]} if cover else set()
        for el in children:
            if el.tag!=qn('w:sectPr') and id(el) not in keep:body.remove(el)
        if cover:
            for p in self.d.paragraphs:
                # Изменения общего Normal не должны растянуть исходный титульник.
                p.paragraph_format.space_before=Pt(0)
                p.paragraph_format.space_after=Pt(0)
                p.paragraph_format.line_spacing=1
                if 'Лабораторная работа №4' in p.text:
                    for r in p.runs:r.text=r.text.replace('№4','№5')
                if p.text.startswith('Тема:'):
                    p.runs[0].text='Тема: «Классификация рукописных букв персонального набора с помощью многослойного персептрона»'
                    for r in p.runs[1:]:r.text=''
        self.normal=self.d.styles['Normal']
        self.normal.font.name='Times New Roman';self.normal.font.size=Pt(12)
        self.normal.paragraph_format.line_spacing=1.15
        self.normal.paragraph_format.space_after=Pt(5)
        for name in ['Heading 1','Heading 2','Title']:
            st=self.d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
            st.font.size=Pt(14 if name=='Title' else 12);st.font.bold=True
            st.paragraph_format.space_before=Pt(10);st.paragraph_format.space_after=Pt(6)
            for border in st.element.xpath('.//w:pBdr'):border.getparent().remove(border)
    def p(self,text,bold=False):
        p=self.d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(text).bold=bold;return p
    def h(self,text):self.d.add_heading(text,1)
    def eq(self,text):
        p=self.d.add_paragraph();m=OxmlElement('m:oMath');r=OxmlElement('m:r');t=OxmlElement('m:t')
        t.text=text;r.append(t);m.append(r);p._p.append(m)
    def table(self,heads,rows):
        t=self.d.add_table(rows=1,cols=len(heads));t.autofit=True
        for c,h in zip(t.rows[0].cells,heads):c.text=str(h)
        trpr=t.rows[0]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:tblHeader'))
        for row in rows:
            cells=t.add_row().cells
            for c,value in zip(cells,row):c.text=str(value)
        for ri,row in enumerate(t.rows):
            for cell in row.cells:
                tcpr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
                for edge in ['top','left','bottom','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
                tcpr.append(borders)
                if ri==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E7E6E6');tcpr.append(shade)
                for p in cell.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(3)
                    for r in p.runs:r.font.size=Pt(10);r.bold=ri==0
        self.p('')
    def photo(self,name,caption):
        files=[ROOT/'photos'/f'{name}{ext}' for ext in ('.jpg','.png','.jpeg')]
        file=next((x for x in files if x.exists()),None)
        if file:self.d.add_picture(str(file),width=Cm(15.7));self.p(caption)
        else:self.p(f'Фотография не предоставлена. Здесь требуется: {caption}. Файл photos/{name}.jpg.',True)
    def code(self,text):
        for line in text.splitlines():
            p=self.d.add_paragraph();p.paragraph_format.line_spacing=1
            p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
            r=p.add_run(line.expandtabs(4));r.font.name='Courier New';r.font.size=Pt(8)
    def save(self,name):self.d.save(ROOT/name)


def summary_rows(res):
    rows=[]
    for h in (2,3,6):
        rr=[v for v in res['runs'] if v['H']==h];ep=[v['epochs'] for v in rr];acc=[v['test']['accuracy'] for v in rr]
        rows.append([h,39*h+3,f'{sum(ep)/5:.1f}',f'{min(ep)}–{max(ep)}',pct(sum(acc)/5),
                     f'{pct(min(acc))}–{pct(max(acc))}',sum(not v['converged'] for v in rr)])
    return rows


def report(res,audit):
    w=Writer(cover=True)
    w.h('Условие и вариант задания')
    w.p('Цель работы: реализовать многослойный персептрон 35–H–3 для классификации персональных рукописных символов; '
        'освоить softmax, категориальную кросс-энтропию, контроль датасета, исследование скрытого слоя и устойчивости к шуму.')
    w.p('Вариант 6. Выполнила Мархель А.Д., группа ИИ-25. Классы — первые три различные буквы фамилии: c1 = М, c2 = А, c3 = Р. '
        'Сетка 7×5, 35 бинарных входов. Hвар = 3, η = 0.20, mmax = 10. Ee = 0.05, лимит 5000 эпох, τ = 0.6.')
    if not res:
        w.p('Статус: подготовлены алгоритм, проверка градиентов, структура экспериментов и сборщик отчёта. '
            'Персональный dataset.txt, чужой почерк и посторонняя буква не предоставлены. '
            'Экспериментальные результаты и Nfill не вычислены. Этот документ пока не является завершённым экспериментальным отчётом.',True)
    else:
        missing=[x for x in ['personal','peer','unknown','pipeline'] if not any((ROOT/'photos'/f'{x}{e}').exists() for e in ['.jpg','.jpeg','.png'])]
        if res['missing'] or missing:w.p('Ещё не заполнены: '+', '.join(res['missing']+[f'фото {x}' for x in missing])+'.',True)
    w.h('Ход работы')
    for i,t in enumerate(['Собрать и вручную оцифровать 30 сеток, фиксировать номера и временной разрыв перед тестом.',
        'Проверить Nfill и средние расстояния Хэмминга, разделить выборки по номеру: 1–7 и 8–10.',
        'Обучить 35–3–3: сигмоида, softmax, CE, обновление после каждого примера.',
        'Провести по пять запусков H = 2, 3, 6, построить требуемые графики.',
        'Проверить инверсию 0–10 клеток, чужой почерк, постороннюю букву и порог отказа.',
        'Выполнить аудит градиентов, рукописную схему и демонстрации режима функционирования.'],1):w.p(f'{i}. {t}')
    w.h('Персональный датасет и его качество')
    w.photo('personal','Лист с 30 собственными символами, подписью Мархель А.Д., ИИ-25, вариантом и датой')
    w.p('Для каждой буквы требуется 10 заметно различных экземпляров. №1–7 образуют обучение (21 объект), №8–10 — тест (9 объектов). '
        'Тестовые экземпляры пишутся после перерыва не менее трёх часов. Сетки оцифровываются автором вручную; OCR не используется.')
    if res:
        x,y,ids=lab.read_dataset(ROOT/'dataset.txt')
        w.code('CLASS 1 SAMPLE 1\n'+lab.grid_text(x[0]))
        q=res['quality'];w.p(f"Nfill = {q['Nfill']}. Среднее внутри классов = {q['intra_mean']:.4f}, между классами = {q['inter_mean']:.4f} клетки.")
        w.table(['Группа пар','Среднее расстояние'],list(q['intra'].items())+list(q['inter'].items()))
        w.p('SHA-256 dataset.txt: '+res['dataset_sha256'])
    else:
        w.p('Формат каждого объекта: CLASS c SAMPLE n, затем 7 строк из 5 символов # или .; строки разворачиваются построчно. '
            'Шаблон data/dataset_template.txt содержит ? и намеренно не принимается программой как готовая выборка. '
            'Nfill и расстояния появятся после замены ? реальными клетками из рукописного листа.')
    w.p('Расстояние Хэмминга — число несовпадающих клеток. Для каждого класса учитываются 45 разных пар, для каждой пары классов — 100 пар. '
        'Внутри каждого класса среднее должно быть не меньше 3. Nfill — сумма единиц по всем 30 объектам; он подписывается на каждом экспериментальном графике.')
    w.h('Архитектура и обучение')
    w.p('Сеть содержит W1 размера 35×H, b1 размера H, W2 размера H×3 и b2 размера 3. Всего 35H + H + 3H + 3 = 39H + 3 параметра. '
        'Начальные веса и смещения равномерны на [−0.5; 0.5]. Базовый seed заранее равен 1; серии используют seed 1…5. Тест не участвует в обновлении весов.')
    for eq in ['h = σ(xW1 + b1)', 'z = hW2 + b2', 'p(k) = exp(z(k) − max z) / ∑ exp(z(l) − max z)',
               'L = −∑ y(k) ln p(k)', '∂L/∂z = p − y',
               'g_hidden = W2 (p − y) ⊙ h ⊙ (1 − h)',
               '∂L/∂W2 = h ⊗ (p − y);   ∂L/∂b2 = p − y',
               '∂L/∂W1 = x ⊗ g_hidden;   ∂L/∂b1 = g_hidden',
               'θ_new = θ_old − η ∂L/∂θ']:
        w.eq(eq)
    w.p('Все производные вычисляются по старым весам до обновлений. После каждого примера выполняется шаг градиентного спуска, '
        'в начале эпохи порядок перемешивается. После эпохи заново считается Es — средняя CE на обучении при фиксированных итоговых весах. '
        'Остановка: Es ≤ 0.05 или 5000 эпох. Es и CE — одна и та же функция потерь; дополнительно на графике показана средняя онлайн CE внутри эпохи, '
        'вычисляемая при меняющихся весах. Это поясняет возможное различие кривых.')
    w.h('Аудит градиентов')
    w.p('Численная проверка выполнена на отдельном искусственном бинарном векторе (не на персональных данных), H = 3, seed = 17, цель (0,1,0). '
        'Проверены все 120 параметров центральной разностью с шагом 10⁻⁵. Максимальная абсолютная невязка = '+f"{audit['max_abs']:.3e}. "+
        'Порог проверки 10⁻⁷; проверка '+('пройдена.' if audit['passed'] else 'НЕ ПРОЙДЕНА.'))
    w.eq('g_num(i) = [L(θ + εe(i)) − L(θ − εe(i))] / (2ε)')
    w.table(['Группа','Максимальная невязка','Относительная L2'],[[k,f"{v['max_abs']:.3e}",f"{v['relative_l2']:.3e}"] for k,v in audit['groups'].items()])
    w.h('Базовый эксперимент и исследование H')
    if res:
        base=res['base'];w.p(f"Базовая сеть 35–3–3, seed 1: эпох {base['epochs']}, Es = {base['Es']:.6f}, сходимость {base['converged']}.")
        for split in ['train','test']:
            e=base[split];w.p(f"{split}: accuracy {pct(e['accuracy'])}; средняя уверенность верных {fmt(e['confidence_correct'])}, неверных {fmt(e['confidence_wrong'])}.")
            w.table(['Истина / прогноз','М','А','Р'],[[lab.LETTERS[i]]+row for i,row in enumerate(e['confusion'])])
        w.table(['H','Параметры','Средние эпохи','min–max','Средняя test accuracy','min–max accuracy','Не сошлось'],summary_rows(res))
        w.p('Эпохи усредняются по всем пяти запускам; не достигший критерия учитывается как 5000 и отдельно отмечается в последнем столбце.')
        for name in res['figures']:
            file=ROOT/'results/figures'/name
            if file.exists():w.d.add_picture(str(file),width=Cm(15.7));w.p('Рисунок — '+name)
        for item in res['weights']:w.p(str(item))
    else:
        w.p('Число эпох, Es, accuracy, матрицы ошибок, уверенность, 15 запусков, карты весов и неуверенные примеры пока не рассчитаны: нет персонального dataset.txt. '
            'Скрипт содержит полный расчёт этих величин. Численные результаты искусственных проверок не подставляются в этот раздел.')
        w.table(['H','Параметры','Запуски'],[[2,81,'seed 1…5'],[3,120,'seed 1…5'],[6,237,'seed 1…5']])
    w.h('Шумовой тест чужой почерк и отказ')
    w.p('Для каждого тестового объекта инвертируются m различных случайных клеток без повторения внутри одной сетки; m = 0…10, по 50 реализаций. '
        'Accuracy измеряется до порога отказа. Порог отказа отдельно оценивается по числу отвергнутых, числу исходно верных среди них, '
        'доле потерь среди всех исходно верных и accuracy оставшихся принятых объектов. Если принятых нет, последняя величина не определена.')
    if res:
        w.table(['m','Все','М','А','Р'],[[r['m'],pct(r['accuracy'])]+[pct(v) for v in r['by_class']] for r in res['noise']['rows']])
        for split,e in [('Свой тест',res['base']['test']),('Чужой почерк',res.get('peer')),('Посторонняя буква',res.get('unknown'))]:
            if e:w.p(f"{split}: отвергнуто {e['rejected']}, исходно верных среди отвергнутых {e['rejected_would_be_correct']}; coverage {pct(e['coverage'])}; accuracy принятых {pct(e.get('accepted_accuracy'))}.")
            else:w.p(split+': исходные сетки ещё не предоставлены.')
    else:w.p('Результаты зависят от настоящих рукописных сеток и пока отсутствуют.')
    w.photo('peer','Шесть символов одногруппника с его собственноручными ФИО группой и датой')
    w.photo('unknown','Посторонняя буква вне набора М А Р')
    w.h('Режим функционирования')
    w.p('Пользователь вводит 7 строк по 5 символов # и .. Выводятся исходная сетка, три вероятности с четырьмя знаками, '
        'класс argmax, уверенность и решение с учётом τ = 0.6. Программа проверяет длину строк и допустимые символы.')
    if res:
        for obj in res['demonstrations']:
            w.p(obj['name'],True);w.code(obj['grid'])
            w.p('; '.join(f'{c}: {v:.4f}' for c,v in zip(lab.LETTERS,obj['probabilities']))+f"; класс {obj['prediction']}; уверенность {obj['confidence']:.4f}; решение {obj['decision']}.")
    else:w.p('Предусмотрены 3 собственных обучающих, 3 собственных тестовых, 2 искажённых, 1 посторонняя буква и 2 объекта чужого почерка — всего 11 демонстраций при наличии всех входных файлов. Сейчас вывести реальные вероятности невозможно.')
    w.h('Рукописная схема пайплайна')
    w.p('Фото листа → ручная оцифровка #/. и 0/1 → Train/Test по номеру → One-hot → MLP 35–H–3 с Softmax → '
        'Shuffle перед эпохой → Online backprop → Stop Es ≤ 0.05 или 5000 эпох. Если нет — возврат к Shuffle; '
        'если да — матрица ошибок и accuracy → шумовой тест и порог отказа → режим функционирования.')
    w.p('Исключены Batch update (нужен онлайн-режим), Sigmoid output + MSE (нужны взаимоисключающие классы и softmax + CE), '
        'переразбиение после обучения, обучение на тесте и удаление неудобных тестовых объектов (искажают независимую оценку).')
    w.photo('pipeline','Рукописная блок-схема с ФИО группой вариантом и датой')
    w.p('В исходном PSAI 2.5.docx раздел назван «Ручной расчёт шага обучения и аудит градиентов», '
        'но конкретные веса и вход для числового ручного шага не заданы. Поэтому приведены вывод производных, '
        'численный аудит и явно требуемая схема; персональные исходные числа ручного шага не выдумывались.')
    w.h('Вывод и ответы на вопросы')
    for i,(q,a) in enumerate(zip(QUESTIONS,answers(res)),1):w.p(f'{i}. {q}',True);w.p(a)
    w.h('Код программы с комментариями')
    w.p('Файл letters_lab5.py. NumPy и Matplotlib; готовые ML-фреймворки, функции softmax и метрик не используются. Сборка этого документа реализована отдельно в build_report.py с библиотекой python-docx.')
    w.code((ROOT/'letters_lab5.py').read_text(encoding='utf-8'))
    w.save('Лабораторная работа №5.docx')


def theory(res):
    source=ROOT/'qa/theory_lr1_4.docx'
    if source.exists():
        d=Document(source)
        for p in d.paragraphs[:5]:
            if 'ЛР1–4' in p.text or 'ЛР1-4' in p.text or 'Лабораторные работы' in p.text:
                p.text='Лабораторные работы 1–5'
        # Исправление содержательной ошибки в старой памятке ЛР1.
        for p in d.paragraphs:
            if p.text.startswith('Нет. При бинарной пороговой активации'):
                p.text=('Да. Один скрытый слой с пороговыми нейронами может формировать невыпуклые области: '
                        'выходной пороговый нейрон способен задавать объединение полупространств. '
                        'Например, h1 = I(x1 ≥ 1), h2 = I(x2 ≥ 1), y = I(h1+h2 ≥ 1). '
                        'Положительный класс {x1 ≥ 1} ∪ {x2 ≥ 1} невыпуклый: точки (1,−2) и (−2,1) '
                        'ему принадлежат, а их середина (−0.5,−0.5) — нет. Пересечение полупространств '
                        'всегда выпукло, но выходной слой не обязан реализовывать только пересечение.')
            elif p.text.startswith('Для формирования невыпуклых и/или несвязных'):
                p.text=('Для более сложных объединений областей дополнительные скрытые слои могут быть удобны. '
                        'Однако невыпуклость сама по себе не требует двух скрытых слоёв; это зависит от '
                        'конкретной функции и количества нейронов.')
        d.add_page_break()
    else:d=Document()
    d.add_heading('Лабораторная работа 5',0)
    d.add_paragraph('Мархель А.Д., ИИ-25, вариант 6. Буквы М, А, Р. H = 3, η = 0.20, mmax = 10.')
    if not res:d.add_paragraph('Теоретические ответы подготовлены. Эмпирические части требуют ваших рукописных данных и обновляются после запуска экспериментов.')
    for i,(q,a) in enumerate(zip(QUESTIONS,answers(res)),1):
        p=d.add_paragraph();p.add_run(f'{i}. {q}').bold=True;d.add_paragraph(a)
    for s in d.sections:
        s.page_width=Cm(21);s.page_height=Cm(29.7);s.left_margin=Cm(3);s.right_margin=Cm(1.5)
    for p in d.paragraphs:
        if p.style and (p.style.name.startswith('Heading') or p.style.name=='Title'):
            for r in p.runs:r.font.color.rgb=RGBColor(0,0,0)
    for st in d.styles:
        for border in st.element.xpath('.//w:pBdr'):
            border.getparent().remove(border)
        if st.name.startswith('Heading') or st.name=='Title':st.font.color.rgb=RGBColor(0,0,0)
    d.save(ROOT/'Теоретические вопросы ЛР1-5.docx')


def manual():
    w=Writer();w.d.add_paragraph('Рукописная часть лабораторной работы 5','Title')
    w.p('На каждом листе: Мархель А.Д., ИИ-25, вариант 6, фактическая дата. Ниже дан текст для переписывания и порядок блоков. Рукописные буквы выполняются отдельно.')
    w.h('Схема обработки данных')
    for t in ['Фото листа с буквами: М, А, Р, по 10 сеток 7×5.',
        'Оцифровка в #/. и 0/1: 35 клеток построчно; контроль Nfill и расстояний Хэмминга.',
        'Train/Test по номеру экземпляра: 1–7 — обучение, 8–10 — тест.',
        'One-hot меток: М → (1,0,0), А → (0,1,0), Р → (0,0,1).',
        'MLP 35–H–3: базовое H = 3, сигмоида скрытого слоя.',
        'Softmax output: три вероятности взаимоисключающих классов.',
        'Shuffle after every epoch: новый порядок в начале каждой эпохи.',
        'Online backprop: η = 0.20, корректировать веса после каждого примера.',
        'Stop: Es ≤ 0.05 или 5000 эпох? «Нет» — назад к Shuffle; «Да» — к оценке.',
        'Матрица ошибок и Accuracy на отдельных обучении и тесте.',
        'Тест с шумом: m = 0…10, по 50 зашумлений каждого тестового примера.',
        'Порог отказа τ = 0.6: max p < τ → «не распознано».',
        'Режим функционирования: 7 строк #/., вероятности, класс, уверенность, отказ.']:
        w.p(t)
    w.p('Прямоугольники соединить стрелками. Проверку Stop оформить ромбом с двумя ветвями. Softmax является частью сети; матрица ошибок, шум и отказ используют уже обученную сеть без обновления её весов.')
    w.h('Почему исключены лишние блоки')
    w.p('Batch update — не соответствует онлайн-режиму; Sigmoid output + MSE — не соответствует softmax с CE для взаимоисключающих классов; '
        'перемешать всё и заново разбить после обучения — нарушает заданное разделение; обучение на тесте и удаление неудобных тестовых примеров — делают оценку предвзятой.')
    w.d.add_page_break()
    w.h('Формулы обратного распространения')
    for eq in ['h = σ(xW1+b1); z = hW2+b2; p = softmax(z)',
               'L = −∑ y(k) ln p(k); ∂L/∂z = p−y',
               'g_hidden = W2(p−y) ⊙ h ⊙ (1−h)',
               '∂L/∂W2 = h ⊗ (p−y); ∂L/∂b2 = p−y',
               '∂L/∂W1 = x ⊗ g_hidden; ∂L/∂b1 = g_hidden',
               'θ_new = θ_old − 0.20 ∂L/∂θ']:
        w.eq(eq)
    w.p('Для числового ручного шага требуются конкретный 35-мерный вход, one-hot цель и начальные веса. В присланном задании они не приведены. Уточните эти числа у преподавателя, если он требует именно числовую подстановку. Формулы и программа численного аудита готовы.')
    w.save('Рукописная часть ЛР5.docx')


def main():
    path=ROOT/'results/results.json'
    res=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if res:
        dataset=ROOT/'dataset.txt'
        if not dataset.exists() or hashlib.sha256(dataset.read_bytes()).hexdigest()!=res['dataset_sha256']:
            raise ValueError('dataset.txt изменён или отсутствует. Заново выполните letters_lab5.py --run перед сборкой отчёта.')
        for name,digest in res.get('source_sha256',{}).items():
            file=ROOT/name
            if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
                raise ValueError(name+' изменён или отсутствует. Повторите --run.')
    audit=lab.gradient_audit()
    (ROOT/'results/gradient_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    if not audit['passed']:raise ArithmeticError('Аудит градиентов не пройден')
    report(res,audit);theory(res);manual()
    print('Собраны отчёт, ответы ЛР1–5 и рукописная часть.')
    print('Статус:', 'результаты из реальных входных файлов' if res else 'ожидается персональный dataset.txt; опытные числа не подставлены')


if __name__=='__main__':main()
