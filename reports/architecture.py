"""Small, experiment-specific architecture diagrams and measured example panels."""
from html import escape

def flow(steps):
    return '<ol class="flow">'+''.join('<li><strong>'+escape(name)+'</strong><span>'+escape(detail)+'</span></li>'
                                       for name,detail in steps)+'</ol>'

def architecture(n):
    title='<div id="architecture" class="arch"><h3>System architecture</h3>'
    if n in ('001','002','003','004','005','006'):
        extra={
            '001':'Both versions use the same network width. The continuous version sends two values between −1 and 1. The two-bit version keeps only their signs.',
            '002':'For the last-picture networks we set the first 65 pixel values to zero. For the alignment network we replace the 130 pixel values with 13 comparisons between pictures and 117 zeros. All five networks have the same number of weights.',
            '003':'A separate input is 1 if the first picture is missing, otherwise 0. Only the first part sees this signal. Two bits allow four messages and three bits allow eight.',
            '004':'The extra input marks a missing picture. In the exact-movement variants, on complete trials the first pixel slot instead holds the signed displacement divided by four. The other 129 slots are zero. Both simplifications act before the network.',
            '005':'An extra input marks the missing first picture. During training the frequency method uses 4 commands × 17 positions = 68 counts. These replace the teaching target on incomplete trials only. No counts enter the network at prediction time.',
            '006':'The extra input is 0 with both pictures, −1 for a short movement with the first picture missing and +1 for a long one with that picture missing. The pooled methods use 68 or 136 counts to construct the training targets. Both discard those counts at prediction time.'
        }[n]
        message={'001':'2 numbers or 2 bits','002':'2 numbers','003':'2 numbers, 2 or 3 bits',
                 '004':'2 numbers or 3 bits','005':'2 numbers','006':'2 numbers'}[n]
        width='131' if n in ('001','002') else '132'
        return title+'''<p>The first part of each network turns observations into a short message. The second part receives that message and a new push command. It cannot look back at the pictures.</p>'''+flow([
            (width+' inputs','130 picture values and the first push'+('' if width=='131' else ', plus one signal')),
            ('Encoder','64 units · ReLU'),
            ('Message',message),
            ('Decoder','Add 4 command indicators → 32 units · ReLU'),
            ('17 outputs','Softmax probability for each position')
        ])+'''<p>Each unit combines the previous values using learned weights and a bias. <b>ReLU</b> sets negative results to zero. The message uses <b>tanh</b> to limit each number to the range from −1 to 1. For bits, we keep only whether each value is nonnegative. The second command switches on one of four indicators. <b>Softmax</b> converts the final scores into probabilities that add up to 100%.</p><p>'''+extra+'''</p><details><summary>Training and parameter counts</summary><p>Every unit connects to every value in the preceding layer. With two message values the layer widths are '''+width+''' → 64 → 2, then 6 → 32 → 17. That gives '''+('9,363' if width=='131' else '9,427')+''' learned weights and biases. '''+('A third bit increases this to 9,524. ' if n in ('003','004') else '')+'''We update weights using backpropagation and Adam after each group of 64 trials. The training loss is cross-entropy, which penalizes low probability on the target positions. '''+('For binary messages, the backward calculation uses the gradient of the smooth tanh value before rounding.' if n in ('001','003','004') else '')+'</p></details></div>'
    if n in ('007','008'):
        common=title+'''<p>Each method sees the same four lights and the name of a cart. Each returns four probabilities, one for each possible distance. We trained the following systems separately.</p>'''+flow([
            ('Inputs','4 lights and a cart name'),('One of four models','Compare the routes below'),('Outputs','Odds of 1, 2, 3 or 4 spaces')
        ])
        models=[
            ('Neural network','4 signed light values + 2 indicators for the name → 16 fully connected hidden units → 4 scores. ReLU sets negative hidden values to zero. Softmax turns scores into probabilities. The network has 180 learned weights and biases, updated by gradient descent after each example.'),
            ('Choose one light','For each cart name maintain four tables, one per light. Each table counts the four outcomes for each on/off state. Use the table with the lowest accumulated log loss before the next update.')]
        if n=='007':
            models.extend([('Ignore lights','Cart name → one row of four counts → normalized frequencies.'),
                           ('Assigned light','Cart name → supplied light → on/off row of four counts → normalized frequencies.')])
        else:
            models.extend([('Add the clues','For each cart name, four signed lights and a constant → a 5 × 4 matrix fitted by regularized least squares → remove negative scores and normalize.'),
                           ('Count pairs','For each cart name compare six light pairs. Each pair has four on/off combinations and four outcome counts per combination. Use the pair with lowest accumulated log loss.')])
        return common+'<div class="scroll"><table><tr><th>Model</th><th>How inputs become outputs</th></tr>'+''.join('<tr><td>'+a+'</td><td>'+b+'</td></tr>' for a,b in models)+'</table></div><p class="note">Each count starts at one so unseen outcomes retain some probability. Log loss penalizes confident wrong predictions more heavily than uncertain ones.</p></div>'
    return ''

def examples(n):
    if n=='001':
        return '<div id="examples"><h3>Example inputs and outputs from the trained networks</h3><p>The pictures and push commands above are the inputs. The two panels show the actual messages and highest-probability predictions. The chart compares the full output distributions. Try gain 3 and gain 4 with seed 0 to see where the two-bit model fails.</p></div>'
    if n=='007':
        return '<div id="examples"><h3>Example inputs and outputs</h3><p>Below, choose an unseen light display and a question. Compare the recorded predictions from all four models with the ideal answer for that input.</p></div>'
    is_cart=n in ('002','003','004','005','006')
    return '''<div id="examples" class="panel" data-exp="'''+n+'''"><h3>Example inputs and outputs</h3>
<p>These predictions come from rerunning the trained systems on held-out examples. The replay reproduced the saved results exactly. Change the input to compare the models on the same trial.</p>
<div class="controls"><label>Training run<select id="exRun"></select></label>'''+('''<label>Trial<select id="exCase"><option value="0">1 · right, then double right</option><option value="1">2 · left, then left</option><option value="2">3 · right, then right</option><option value="3">4 · right, then double right</option></select></label>''' if is_cart else '''<label>Reliability<select id="exLevel"><option value="0.75">75%</option><option value="1">100%</option><option value="0.5">50%</option></select></label><label>Test display<select id="exCase"><option>0111</option><option>0000</option><option>1000</option><option>1111</option></select></label><label>Question<select id="exQuery"><option>Cart A</option><option>Cart B</option></select></label>''')+('''<label>Observation<select id="exMissing"><option value="visible">Complete</option><option value="masked">First picture missing</option></select></label>''' if n in ('003','004','005','006') else '')+'''</div>
<div id="exOutput" aria-live="polite"></div></div>'''
