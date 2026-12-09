"""Minimal demonstration with synthetic probabilities, not experimental results."""
from dgmark.verification import extract_bits, verify


def main():
    # Synthetic balanced signature and query-score table.
    carriers = []
    scores = {}
    for i in range(32):
        q1, q2 = (4*i, 4*i+1), (4*i+2, 4*i+3)
        bit = i % 2
        carriers.append(dict(q1=q1, q2=q2, before_end=1, after_end=2, bit=bit))
        scores[(q1, 1)] = .5
        scores[(q1, 2)] = .8 if bit else .2
        scores[(q2, 1)] = scores[(q2, 2)] = .5

    def predict(edge, end):
        return scores[(tuple(edge), end)]

    recovered = extract_bits(predict, carriers)
    report = verify([c['bit'] for c in carriers], recovered)
    print('WSR:', report['watermark_success_rate'])
    print('Fisher p-value:', report['p_fisher_one_sided'])
    print('Verified:', report['verified'])


if __name__ == '__main__':
    main()
