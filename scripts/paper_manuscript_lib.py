#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Document model, LaTeX/Markdown renderers and DOCX post-processing."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Verified bibliography
# ---------------------------------------------------------------------------

BIB: dict[str, dict] = {
    "lyu2026infofield3d": {
        "type": "misc",
        "author": "Lyu, Huan and Luo, Yawei",
        "title": "InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning",
        "howpublished": "arXiv:2611.29230",
        "year": "2026",
        "md": "H. Lyu, Y. Luo, InfoField3D: Differentiable information field for embodied task-oriented view planning, arXiv:2611.29230 (2026).",
    },
    "zhang2026feature": {
        "type": "article",
        "author": "Zhang, Pan and Ma, Yaodong and He, Wantao and Zhong, Zibin and Zhong, Kai and Li, Zhongwei",
        "title": "Feature-oriented automatic viewpoint planning for structured-light 3D measurement",
        "journal": "Optics and Laser Technology",
        "volume": "203",
        "pages": "116282",
        "year": "2026",
        "doi": "10.1016/j.optlastec.2026.116282",
        "md": "P. Zhang, Y. Ma, W. He, Z. Zhong, K. Zhong, Z. Li, Feature-oriented automatic viewpoint planning for structured-light 3D measurement, Optics and Laser Technology 203 (2026) 116282. https://doi.org/10.1016/j.optlastec.2026.116282",
    },
    "scott2003view": {
        "type": "article",
        "author": "Scott, William R. and Roth, Gerhard and Rivest, Jean-Francois",
        "title": "View planning for automated three-dimensional object reconstruction and inspection",
        "journal": "ACM Computing Surveys",
        "volume": "35",
        "number": "1",
        "pages": "64--96",
        "year": "2003",
        "doi": "10.1145/641865.641868",
        "md": "W. R. Scott, G. Roth, J.-F. Rivest, View planning for automated three-dimensional object reconstruction and inspection, ACM Computing Surveys 35 (1) (2003) 64--96.",
    },
    "gorthi2010fringe": {
        "type": "article",
        "author": "Gorthi, Sai Siva and Rastogi, Pramod",
        "title": "Fringe projection techniques: Whither we are?",
        "journal": "Optics and Lasers in Engineering",
        "volume": "48",
        "number": "2",
        "pages": "133--140",
        "year": "2010",
        "md": "S. S. Gorthi, P. Rastogi, Fringe projection techniques: Whither we are?, Optics and Lasers in Engineering 48 (2) (2010) 133--140.",
    },
    "salvi2004pattern": {
        "type": "article",
        "author": "Salvi, Joaquim and Pages, Jordi and Batlle, Joan",
        "title": "Pattern codification strategies in structured light systems",
        "journal": "Pattern Recognition",
        "volume": "37",
        "number": "4",
        "pages": "827--849",
        "year": "2004",
        "doi": "10.1016/j.patcog.2003.10.002",
        "md": "J. Salvi, J. Pages, J. Batlle, Pattern codification strategies in structured light systems, Pattern Recognition 37 (4) (2004) 827--849. https://doi.org/10.1016/j.patcog.2003.10.002",
    },
    "zhang2010recent": {
        "type": "article",
        "author": "Zhang, Song",
        "title": "Recent progresses on real-time 3D shape measurement using digital fringe projection techniques",
        "journal": "Optics and Lasers in Engineering",
        "volume": "48",
        "number": "2",
        "pages": "149--158",
        "year": "2010",
        "doi": "10.1016/j.optlaseng.2009.03.008",
        "md": "S. Zhang, Recent progresses on real-time 3D shape measurement using digital fringe projection techniques, Optics and Lasers in Engineering 48 (2) (2010) 149--158. https://doi.org/10.1016/j.optlaseng.2009.03.008",
    },
    "yang2026degeneracy": {
        "type": "article",
        "author": "Yang, Jie and Gai, Shaoyan and Da, Feipeng",
        "title": "Visibility-Constrained Model-Based Point Cloud Registration With Degeneracy-Aware View Planning for Robotic Manipulation",
        "journal": "IEEE Transactions on Visualization and Computer Graphics",
        "volume": "32",
        "number": "12",
        "pages": "10642--10656",
        "year": "2026",
        "doi": "10.1109/TVCG.2026.3741083",
        "md": "J. Yang, S. Gai, F. Da, Visibility-constrained model-based point cloud registration with degeneracy-aware view planning for robotic manipulation, IEEE Transactions on Visualization and Computer Graphics 32 (12) (2026) 10642--10656.",
    },
    "li2024frequency": {
        "type": "misc",
        "author": "Li, Monica M. Q. and Lajoie, Pierre-Yves and Beltrame, Giovanni",
        "title": "Frequency-based View Selection in Gaussian Splatting Reconstruction",
        "howpublished": "arXiv:2409.16470",
        "year": "2024",
        "md": "M. M. Q. Li, P.-Y. Lajoie, G. Beltrame, Frequency-based view selection in Gaussian splatting reconstruction, arXiv:2409.16470 (2024).",
    },
    "jin2023neunbv": {
        "type": "inproceedings",
        "author": "Jin, Liren and Chen, Xieyuanli and Ruckin, Julius and Popovic, Marija",
        "title": "NeU-NBV: Next Best View Planning Using Uncertainty Estimation in Image-Based Neural Rendering",
        "booktitle": "2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)",
        "pages": "11305--11312",
        "year": "2023",
        "doi": "10.1109/IROS55552.2023.10342226".replace("226", "226"),
        "md": "L. Jin, X. Chen, J. Ruckin, M. Popovic, NeU-NBV: Next best view planning using uncertainty estimation in image-based neural rendering, in: Proc. 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023, pp. 11305--11312. doi:10.1109/IROS55552.2023.10342226.",
    },
    "dosi2026intelx": {
        "type": "misc",
        "author": "Dosi, Saurav and Kadosh, Itay and Xiang, Yu",
        "title": "IntelX: Autonomous Indoor Exploration via Local Coverage Gain Prediction and Structure-Aware Planning",
        "howpublished": "arXiv:2612.40651",
        "year": "2026",
        "md": "S. Dosi, I. Kadosh, Y. Xiang, IntelX: Autonomous indoor exploration via local coverage gain prediction and structure-aware planning, arXiv:2612.40651 (2026).",
    },
    "jeong2026informative": {
        "type": "misc",
        "author": "Jeong, Seunghoon and Lee, Eunho and Kim, Jeongyun and Kim, Ayoung",
        "title": "Informative Object-centric Next Best View for Object-aware 3D Gaussian Splatting in Cluttered Scenes",
        "howpublished": "arXiv:2602.08266",
        "year": "2026",
        "md": "S. Jeong, E. Lee, J. Kim, A. Kim, Informative object-centric next best view for object-aware 3D Gaussian splatting in cluttered scenes, arXiv:2602.08266 (2026).",
    },
    "li2024activesplat": {
        "type": "misc",
        "author": "Li, Yuetao and Kuang, Zijia and Li, Ting and Zhou, Guyue and Zhang, Shaohui and Yan, Zike",
        "title": "ActiveSplat: High-Fidelity Scene Reconstruction through Active Gaussian Splatting",
        "howpublished": "arXiv:2410.21955",
        "year": "2024",
        "md": "Y. Li, Z. Kuang, T. Li, G. Zhou, S. Zhang, Z. Yan, ActiveSplat: High-fidelity scene reconstruction through active Gaussian splatting, arXiv:2410.21955 (2024).",
    },
    "sarawagi2026world": {
        "type": "misc",
        "author": "Sarawagi, Nikita and Manyar, Omey M. and Gupta, Satyandra K.",
        "title": "Incorporating World Models in Decision Making for Next Best View Selection in Active Sensing",
        "howpublished": "arXiv:2611.13229",
        "year": "2026",
        "md": "N. Sarawgi, O. M. Manyar, S. K. Gupta, Incorporating world models in decision making for next best view selection in active sensing, arXiv:2611.13229 (2026).",
    },
    "kerbl2023gaussian": {
        "type": "article",
        "author": "Kerbl, Bernhard and Kopanas, Georgios and Leimkuhler, Thomas and Drettakis, George",
        "title": "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
        "journal": "ACM Transactions on Graphics",
        "volume": "42",
        "number": "4",
        "pages": "139:1--139:14",
        "year": "2023",
        "doi": "10.1145/3592433",
        "md": "B. Kerbl, G. Kopanas, T. Leimkuhler, G. Drettakis, 3D Gaussian splatting for real-time radiance field rendering, ACM Transactions on Graphics 42 (4) (2023) 139.",
    },
    "jcgm2008gum": {
        "type": "techreport",
        "author": "{{Joint Committee for Guides in Metrology}}",
        "title": "Evaluation of measurement data --- Guide to the expression of uncertainty in measurement",
        "institution": "BIPM",
        "number": "JCGM 100:2008",
        "year": "2008",
        "md": "Joint Committee for Guides in Metrology (JCGM), Evaluation of measurement data -- Guide to the expression of uncertainty in measurement (GUM), JCGM 100:2008, BIPM, 2008.",
    },
    "wilcoxon1945": {
        "type": "article",
        "author": "Wilcoxon, Frank",
        "title": "Individual comparisons by ranking methods",
        "journal": "Biometrics Bulletin",
        "volume": "1",
        "number": "6",
        "pages": "80--83",
        "year": "1945",
        "md": "F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bulletin 1 (6) (1945) 80--83.",
    },
    "holm1979": {
        "type": "article",
        "author": "Holm, Sture",
        "title": "A simple sequentially rejective multiple test procedure",
        "journal": "Scandinavian Journal of Statistics",
        "volume": "6",
        "number": "2",
        "pages": "65--70",
        "year": "1979",
        "md": "S. Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6 (2) (1979) 65--70.",
    },
    "efron1993bootstrap": {
        "type": "book",
        "author": "Efron, Bradley and Tibshirani, Robert J.",
        "title": "An Introduction to the Bootstrap",
        "publisher": "Chapman & Hall",
        "year": "1993",
        "md": "B. Efron, R. J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall, 1993.",
    },
    "zhou2018open3d": {
        "type": "misc",
        "author": "Zhou, Qian-Yi and Park, Jaesik and Koltun, Vladlen",
        "title": "Open3D: A Modern Library for 3D Data Processing",
        "howpublished": "arXiv:1801.09847",
        "year": "2018",
        "md": "Q.-Y. Zhou, J. Park, V. Koltun, Open3D: A modern library for 3D data processing, arXiv:1801.09847 (2018).",
    },
    "bajcsy1988active": {
        "type": "article",
        "author": "Bajcsy, Ruzena",
        "title": "Active perception",
        "journal": "Proceedings of the IEEE",
        "volume": "76",
        "number": "8",
        "pages": "966--1005",
        "year": "1988",
        "doi": "10.1109/5.5968",
        "md": "R. Bajcsy, Active perception, Proceedings of the IEEE 76 (8) (1988) 966--1005.",
    },
    "zhang2018highspeed": {
        "type": "article",
        "author": "Zhang, Song",
        "title": "High-speed 3D shape measurement with structured light methods: A review",
        "journal": "Optics and Lasers in Engineering",
        "volume": "106",
        "pages": "119--131",
        "year": "2018",
        "doi": "10.1016/j.optlaseng.2018.02.017",
        "md": "S. Zhang, High-speed 3D shape measurement with structured light methods: A review, Optics and Lasers in Engineering 106 (2018) 119--131. https://doi.org/10.1016/j.optlaseng.2018.02.017",
    },
    "jeught2016realtime": {
        "type": "article",
        "author": "{Van der Jeught}, Sam and Dirckx, Joris J. J.",
        "title": "Real-time structured light profilometry: a review",
        "journal": "Optics and Lasers in Engineering",
        "volume": "87",
        "pages": "18--31",
        "year": "2016",
        "doi": "10.1016/j.optlaseng.2016.01.011",
        "md": "S. Van der Jeught, J. J. J. Dirckx, Real-time structured light profilometry: a review, Optics and Lasers in Engineering 87 (2016) 18--31. https://doi.org/10.1016/j.optlaseng.2016.01.011",
    },
    "sansoni2009stateof": {
        "type": "article",
        "author": "Sansoni, Giovanna and Trebeschi, Marco and Docchio, Franco",
        "title": "State-of-the-Art and Applications of 3D Imaging Sensors in Industry, Cultural Heritage, Medicine, and Criminal Investigation",
        "journal": "Sensors",
        "volume": "9",
        "number": "1",
        "pages": "568--601",
        "year": "2009",
        "doi": "10.3390/s90100568",
        "md": "G. Sansoni, M. Trebeschi, F. Docchio, State-of-the-art and applications of 3D imaging sensors in industry, cultural heritage, medicine, and criminal investigation, Sensors 9 (1) (2009) 568--601. https://doi.org/10.3390/s90100568",
    },
    "bircher2016receding": {
        "type": "inproceedings",
        "author": "Bircher, Andreas and Kamel, Mina and Alexis, Kostas and Oleynikova, Helen and Siegwart, Roland",
        "title": "Receding horizon Next-Best-View planner for 3D exploration",
        "booktitle": "Proceedings of the 2016 IEEE International Conference on Robotics and Automation (ICRA)",
        "pages": "1462--1468",
        "year": "2016",
        "doi": "10.1109/ICRA.2016.7487281",
        "md": "A. Bircher, M. Kamel, K. Alexis, H. Oleynikova, R. Siegwart, Receding horizon ``Next-Best-View'' planner for 3D exploration, in: Proceedings of the 2016 IEEE International Conference on Robotics and Automation (ICRA), 2016, pp. 1462--1468. https://doi.org/10.1109/ICRA.2016.7487281",
    },
    "kriegel2015efficient": {
        "type": "article",
        "author": "Kriegel, Simon and Rink, Christian and Bodenm{\"u}ller, Tim and Suppa, Michael",
        "title": "Efficient next-best-scan planning for autonomous 3D surface reconstruction of unknown objects",
        "journal": "Journal of Real-Time Image Processing",
        "volume": "10",
        "number": "4",
        "pages": "611--631",
        "year": "2015",
        "doi": "10.1007/s11554-013-0386-6",
        "md": "S. Kriegel, C. Rink, T. Bodenmüller, M. Suppa, Efficient next-best-scan planning for autonomous 3D surface reconstruction of unknown objects, Journal of Real-Time Image Processing 10 (4) (2015) 611--631. https://doi.org/10.1007/s11554-013-0386-6",
    },
    "delmerico2018comparison": {
        "type": "article",
        "author": "Delmerico, Jeffrey and Isler, Stefan and Sabzevari, Reza and Scaramuzza, Davide",
        "title": "A comparison of volumetric information gain metrics for active 3D object reconstruction",
        "journal": "Autonomous Robots",
        "volume": "42",
        "number": "2",
        "pages": "197--208",
        "year": "2018",
        "doi": "10.1007/s10514-017-9634-0",
        "md": "J. Delmerico, S. Isler, R. Sabzevari, D. Scaramuzza, A comparison of volumetric information gain metrics for active 3D object reconstruction, Autonomous Robots 42 (2) (2018) 197--208. https://doi.org/10.1007/s10514-017-9634-0",
    },
    "krainin2011autonomous": {
        "type": "inproceedings",
        "author": "Krainin, Michael and Curless, Brian and Fox, Dieter",
        "title": "Autonomous generation of complete 3D object models using next best view manipulation planning",
        "booktitle": "Proceedings of the 2011 IEEE International Conference on Robotics and Automation (ICRA)",
        "pages": "5031--5037",
        "year": "2011",
        "doi": "10.1109/ICRA.2011.5980429",
        "md": "M. Krainin, B. Curless, D. Fox, Autonomous generation of complete 3D object models using next best view manipulation planning, in: Proceedings of the 2011 IEEE International Conference on Robotics and Automation (ICRA), 2011, pp. 5031--5037. https://doi.org/10.1109/ICRA.2011.5980429",
    },
    "vasquez2014view": {
        "type": "inproceedings",
        "author": "{Vasquez-Gomez}, Juan Irving and Sucar, Luis Enrique and Murrieta-Cid, Rafael",
        "title": "View planning for 3D object reconstruction with a mobile manipulator robot",
        "booktitle": "Proceedings of the 2014 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)",
        "pages": "4227--4233",
        "year": "2014",
        "doi": "10.1109/IROS.2014.6943158",
        "md": "J. I. Vasquez-Gomez, L. E. Sucar, R. Murrieta-Cid, View planning for 3D object reconstruction with a mobile manipulator robot, in: Proceedings of the 2014 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2014, pp. 4227--4233. https://doi.org/10.1109/IROS.2014.6943158",
    },
    "mendoza2020supervised": {
        "type": "article",
        "author": "Mendoza, Miguel and {Vasquez-Gomez}, Juan Irving and Taud, Hind and Sucar, Luis Enrique and Reta, Carolina",
        "title": "Supervised learning of the next-best-view for 3D object reconstruction",
        "journal": "Pattern Recognition Letters",
        "volume": "133",
        "pages": "224--231",
        "year": "2020",
        "doi": "10.1016/j.patrec.2020.02.024",
        "md": "M. Mendoza, J. I. Vasquez-Gomez, H. Taud, L. E. Sucar, C. Reta, Supervised learning of the next-best-view for 3D object reconstruction, Pattern Recognition Letters 133 (2020) 224--231. https://doi.org/10.1016/j.patrec.2020.02.024",
    },
    "connolly1985determination": {
        "type": "inproceedings",
        "author": "Connolly, C.",
        "title": "The determination of next best views",
        "booktitle": "Proceedings of the 1985 IEEE International Conference on Robotics and Automation",
        "volume": "2",
        "pages": "432--435",
        "year": "1985",
        "doi": "10.1109/ROBOT.1985.1087372",
        "md": "C. Connolly, The determination of next best views, in: Proceedings of the 1985 IEEE International Conference on Robotics and Automation, Vol. 2, 1985, pp. 432--435. https://doi.org/10.1109/ROBOT.1985.1087372",
    },
    "besl1992method": {
        "type": "article",
        "author": "Besl, Paul J. and McKay, Neil D.",
        "title": "A method for registration of 3-D shapes",
        "journal": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
        "volume": "14",
        "number": "2",
        "pages": "239--256",
        "year": "1992",
        "doi": "10.1109/34.121791",
        "md": "P. J. Besl, N. D. McKay, A method for registration of 3-D shapes, IEEE Transactions on Pattern Analysis and Machine Intelligence 14 (2) (1992) 239--256. https://doi.org/10.1109/34.121791",
    },
    "zhang2000flexible": {
        "type": "article",
        "author": "Zhang, Zhengyou",
        "title": "A flexible new technique for camera calibration",
        "journal": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
        "volume": "22",
        "number": "11",
        "pages": "1330--1334",
        "year": "2000",
        "doi": "10.1109/34.888718",
        "md": "Z. Zhang, A flexible new technique for camera calibration, IEEE Transactions on Pattern Analysis and Machine Intelligence 22 (11) (2000) 1330--1334. https://doi.org/10.1109/34.888718",
    },
    "xia2026measurability": {
        "type": "article",
        "author": "Xia, Ruiheng and Chen, Hongqiang and Zhang, Yi and Deng, Hua",
        "title": "Measurability and measurement path planning of multi-line structured light 3D profiling",
        "journal": "Measurement",
        "volume": "273",
        "pages": "121172",
        "year": "2026",
        "doi": "10.1016/j.measurement.2026.121172",
        "md": "R. Xia, H. Chen, Y. Zhang, H. Deng, Measurability and measurement path planning of multi-line structured light 3D profiling, Measurement 273 (2026) 121172. https://doi.org/10.1016/j.measurement.2026.121172",
    },
}

# Fix author spelling/DOI literals cleanly at module load.
BIB["jin2023neunbv"]["author"] = "Jin, Liren and Chen, Xieyuanli and R{\"u}ckin, Julius and Popovi{\'c}, Marija"
BIB["jin2023neunbv"]["doi"] = "10.1109/IROS55552.2023.10342226"
BIB["jin2023neunbv"]["md"] = "L. Jin, X. Chen, J. Rückin, M. Popović, NeU-NBV: Next best view planning using uncertainty estimation in image-based neural rendering, in: Proc. 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023, pp. 11305–11312. doi:10.1109/IROS55552.2023.10342226."
BIB["jcgm2008gum"]["md"] = "Joint Committee for Guides in Metrology (JCGM), Evaluation of measurement data — Guide to the expression of uncertainty in measurement (GUM), JCGM 100:2008, BIPM, 2008."
BIB["zhang2026feature"]["journal"] = "Optics \\& Laser Technology"
BIB["zhang2026feature"]["md"] = "P. Zhang, Y. Ma, W. He, Z. Zhong, K. Zhong, Z. Li, Feature-oriented automatic viewpoint planning for structured-light 3D measurement, Optics & Laser Technology 203 (2026) 116282. https://doi.org/10.1016/j.optlastec.2026.116282"
BIB["zhang2026feature"]["title"] = "Feature-oriented automatic viewpoint planning for structured-light 3D measurement"
BIB["lyu2026infofield3d"]["title"] = "InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning"
BIB["lyu2026infofield3d"]["year"] = "2026"
BIB["lyu2026infofield3d"]["md"] = "H. Lyu, Y. Luo, InfoField3D: Differentiable information field for embodied task-oriented view planning, arXiv:2611.29230 (2026)."
BIB["kerbl2023gaussian"]["author"] = "Kerbl, Bernhard and Kopanas, Georgios and Leimk{\\\"u}hler, Thomas and Drettakis, George"
BIB["fedorov1972theory"] = {
    "type": "book",
    "author": "Fedorov, Valerii V.",
    "title": "Theory of Optimal Experiments",
    "publisher": "Academic Press",
    "address": "New York",
    "year": "1972",
    "md": "V. V. Fedorov, Theory of Optimal Experiments, Academic Press, New York, 1972.",
}
BIB["atkinson2007optimum"] = {
    "type": "book",
    "author": "Atkinson, Anthony C. and Donev, Alexander N. and Tobias, Randall D.",
    "title": "Optimum Experimental Designs, with SAS",
    "publisher": "Oxford University Press",
    "address": "Oxford",
    "year": "2007",
    "edition": "2nd",
    "md": "A. C. Atkinson, A. N. Donev, R. D. Tobias, Optimum Experimental Designs, with SAS, 2nd ed., Oxford University Press, Oxford, 2007.",
}
BIB["bishop2006pattern"] = {
    "type": "book",
    "author": "Bishop, Christopher M.",
    "title": "Pattern Recognition and Machine Learning",
    "publisher": "Springer",
    "address": "New York",
    "year": "2006",
    "md": "C. M. Bishop, Pattern Recognition and Machine Learning, Springer, New York, 2006.",
}


def bibtex_dump(keys) -> str:
    out = []
    for k in keys:
        e = BIB[k]
        lines = [f"@{e['type']}{{{k},"]
        for fk, fv in e.items():
            if fk in ("type", "md"):
                continue
            lines.append(f"  {fk} = {{{fv}}},")
        out.append("\n".join(lines[:-1]) + "\n}\n")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Inline text and cross-reference resolution
# ---------------------------------------------------------------------------

TEX_ESC = {
    "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


TEX_PLAIN_UNICODE = {
    "°": r"$^{\circ}$",
    "±": r"$\pm$",
    "Δ": r"$\Delta$",
    "…": r"\ldots{}",
    "∈": r"$\in$",
    "−": "-",
    "–": "--",
    "—": "---",
    "×": r"$\times$",
}


TEX_MATH_UNICODE = {
    "Δ": r"\Delta ", "±": r"\pm ", "∈": r"\in ", "−": "-", "°": r"^{\circ}",
    "×": r"\times ", "…": r"\ldots ", "–": "-", "—": "-",
}


def _tex_math_ascii(s: str) -> str:
    for k, v in TEX_MATH_UNICODE.items():
        s = s.replace(k, v)
    return s


def _tex_escape_plain(s: str) -> str:
    esc = "".join(TEX_ESC.get(c, c) for c in s)
    for k, v in TEX_PLAIN_UNICODE.items():
        esc = esc.replace(k, v)
    return esc


def _fmt_bold_italic(s: str, mode: str) -> str:
    # Bold first, then italic (non-greedy, only matching simple non-nested spans).
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: (r"\textbf{" if mode == "tex" else "**") + m.group(1) + (r"}" if mode == "tex" else "**"), s)
    if mode == "tex":
        s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"\\emph{\1}", s)
    return s


def convert_inline(text: str, mode: str, ctx: dict) -> str:
    """Convert inline markup for LaTeX (mode='tex') or Markdown (mode='md').

    Supported tokens:
      $...$ math, **bold**, *italic*, `code`, {{cite:a,b}}, {{fig:k}}, {{tab:k}}, {{eq:k}}.
    """
    # Pass 1: extract protected atomic segments ($math$, refs, cites, code).
    store: list[str] = []

    def keep(val: str) -> str:
        store.append(val)
        return f"\x00{len(store) - 1}\x00"

    # Equations / figures / tables / citations.
    text = normalize_tokens(text)

    def repl_cite(m):
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        if mode == "tex":
            return keep(r"\cite{" + ",".join(keys) + "}")
        nums = sorted(ctx["cite_num"][k] for k in keys)
        return keep(_compress_nums(nums))

    text = re.sub(r"\{\{cite:([^}]+)\}\}", repl_cite, text)
    text = re.sub(r"\{\{fig:([^}]+)\}\}", lambda m: keep((r"Fig.~" if mode == "tex" else "Fig. ") + (r"\ref{fig:" + m.group(1).strip() + "}" if mode == "tex" else str(ctx["fig_num"][m.group(1).strip()]))), text)
    text = re.sub(r"\{\{tab:([^}]+)\}\}", lambda m: keep((r"Table~" if mode == "tex" else "Table ") + (r"\ref{tab:" + m.group(1).strip() + "}" if mode == "tex" else str(ctx["tab_num"][m.group(1).strip()]))), text)
    text = re.sub(
        r"\{\{eqnum:([^}]+)\}\}",
        lambda m: keep(r"\ref{eq:" + m.group(1).strip() + "}" if mode == "tex" else str(ctx["eq_num"].get(m.group(1).strip(), "?"))),
        text,
    )
    text = re.sub(
        r"\{\{eq:([^}]+)\}\}",
        lambda m: keep(r"Eq.~(\ref{eq:" + m.group(1).strip() + "})" if mode == "tex" else f"Eq. ({ctx['eq_num'].get(m.group(1).strip(), '?')})"),
        text,
    )
    text = re.sub(r"\$([^$]+)\$", lambda m: keep("$" + m.group(1) + "$"), text)
    text = re.sub(r"`([^`]+)`", lambda x: keep((r"\texttt{" + _tex_escape_code(x.group(1)) + "}") if mode == "tex" else ("`" + x.group(1) + "`")), text)

    # Pass 2: escape and format plain text chunks.
    chunks = re.split(r"(\x00\d+\x00)", text)
    for i, ch in enumerate(chunks):
        if ch.startswith("\x00") and ch.endswith("\x00"):
            continue
        if mode == "tex":
            ch = _tex_escape_plain(ch)
        chunks[i] = _fmt_bold_italic(ch, mode)
    joined = "".join(chunks)
    joined = re.sub(r"\x00(\d+)\x00", lambda m: store[int(m.group(1))], joined)
    return joined


def _tex_escape_code(s: str) -> str:
    for a, b in (("−", "-"), ("–", "-"), ("—", "--"), ("…", "..."), ("±", "+/-"), ("°", " deg"), ("×", "x"), ("Δ", "d"), ("∈", "in")):
        s = s.replace(a, b)
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("{", r"\{").replace("}", r"\}")


def _compress_nums(nums: list[int]) -> str:
    if not nums:
        return "[]"
    nums = sorted(set(nums))
    runs = []
    st = pr = nums[0]
    for n in nums[1:]:
        if n == pr + 1:
            pr = n
            continue
        runs.append((st, pr))
        st = pr = n
    runs.append((st, pr))
    parts = []
    for a, b in runs:
        if b - a >= 2:
            parts.append(f"{a}–{b}")
        elif b - a == 1:
            parts.extend([str(a), str(b)])
        else:
            parts.append(str(a))
    return "[" + ", ".join(parts) + "]"


# ---------------------------------------------------------------------------
# Block helpers (single source model)
# ---------------------------------------------------------------------------

def H(level: int, text: str, label: str = "") -> dict:
    return {"type": "h", "level": level, "text": text, "label": label}


def P(text: str) -> dict:
    return {"type": "p", "text": text}


def ITEMS(items: list[str]) -> dict:
    return {"type": "items", "items": items}


def EQ(tex: str, label: str = "") -> dict:
    return {"type": "eq", "tex": tex, "label": label}


def FIG(key: str, filename: str, caption: str, width: float = 1.0) -> dict:
    return {"type": "fig", "key": key, "filename": filename, "caption": caption, "width": width}


def TAB(key: str, caption: str, headers: list[str], rows: list[list[str]], align: str = "", note: str = "", font_small: bool = True) -> dict:
    return {"type": "tab", "key": key, "caption": caption, "headers": headers, "rows": rows, "align": align, "note": note, "small": font_small}


def PRELUDE(kind: str, payload) -> dict:
    # kind: abstract, keywords, highlights, nomenclature (list of (sym, desc)), titleblock
    return {"type": "meta", "kind": kind, "payload": payload}


# ---------------------------------------------------------------------------
# Pre-scan numbering (assigns sequential Fig./Table/Eq. numbers and citation order)
# ---------------------------------------------------------------------------


def normalize_tokens(text: str) -> str:
    """Unify single-brace tokens produced by f-string escaping to canonical {{...}} form."""
    return re.sub(r"(?<!\{)\{(eqnum|eq|fig|tab|cite):([^{}]+)\}(?!\})", r"{{\1:\2}}", text)

def prepare_ctx(blocks: list[dict], abstract_text: str = "") -> dict:
    fig_num, tab_num, eq_num = {}, {}, {}
    cite_order: list[str] = []
    cite_num: dict[str, int] = {}

    def scan_text(s: str):
        s = normalize_tokens(str(s))
        for m in re.finditer(r"\{\{cite:([^}]+)\}\}", s):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    if k not in BIB:
                        raise KeyError(f"Unknown bibliography key: {k}")
                    if k not in cite_num:
                        cite_num[k] = len(cite_order) + 1
                        cite_order.append(k)

    abstract_text = normalize_tokens(abstract_text) if abstract_text else ""
    if abstract_text:
        scan_text(abstract_text)

    for b in blocks:
        b["text"] = normalize_tokens(b["text"]) if b.get("text") else b.get("text")
        if b["type"] == "h" or b["type"] == "p":
            scan_text(b["text"])
        elif b["type"] == "items":
            for it in b["items"]:
                scan_text(it)
        elif b["type"] == "fig":
            if b["key"] not in fig_num:
                fig_num[b["key"]] = len(fig_num) + 1
            scan_text(b["caption"])
        elif b["type"] == "tab":
            if b["key"] not in tab_num:
                tab_num[b["key"]] = len(tab_num) + 1
            for h in b["headers"]:
                scan_text(str(h))
            for row in b["rows"]:
                for c in row:
                    scan_text(str(c))
            scan_text(b.get("note", ""))
            scan_text(b["caption"])
        elif b["type"] == "eq":
            if b.get("label") and b["label"] not in eq_num:
                eq_num[b["label"]] = len(eq_num) + 1
        elif b["type"] == "meta" and b["kind"] == "nomenclature":
            for sym, desc in b["payload"]:
                scan_text(sym)
                scan_text(desc)
    # Any labels referenced in text before placement get their placement number.
    return {"fig_num": fig_num, "tab_num": tab_num, "eq_num": eq_num, "cite_num": cite_num, "cite_order": cite_order}


# ---------------------------------------------------------------------------
# LaTeX renderer
# ---------------------------------------------------------------------------

def render_latex(blocks: list[dict], meta: dict) -> str:
    blocks = [dict(b) for b in blocks]
    ctx = prepare_ctx(blocks, meta.get("abstract", ""))
    lines: list[str] = [
        r"\documentclass[preprint,12pt]{elsarticle}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,amssymb,bm}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{multirow}",
        r"\usepackage{array}",
        r"\usepackage{url}",
        r"\usepackage{xcolor}",
        r"\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}",
        r"\usepackage{caption}",
        r"\captionsetup[table]{skip=6pt,labelfont=bf,font=small}",
        r"\captionsetup[figure]{labelfont=bf,font=small}",
        r"\biboptions{sort&compress}",
        r"\emergencystretch=3em",
        r"\journal{Optics \& Laser Technology}",
        r"\begin{document}",
        r"\begin{frontmatter}",
        r"\title{" + _tex_escape_plain(meta["title"]) + "}",
        r"\author[a]{" + meta.get("author1", "Author Name Placeholder One") + r"\corref{cor1}}",
        r"\ead{" + meta.get("email1", "author1@example.com") + "}",
        r"\author[a]{" + meta.get("author2", "Author Name Placeholder Two") + "}",
        r"\cortext[cor1]{Corresponding author.}",
        r"\affiliation[a]{organization={Affiliation placeholder (to be completed by authors)}, addressline={Address line}, city={City}, country={Country}}",
        r"\begin{abstract}",
        convert_manuscript_inline(meta["abstract"], ctx, "tex"),
        r"\end{abstract}",
        r"\begin{keyword}",
        " \\sep ".join(meta["keywords"]),
        r"\end{keyword}",
        r"\end{frontmatter}",
        "",
    ]

    for b in blocks:
        t = b["type"]
        if t == "meta":
            k = b["kind"]
            if k == "graphical_abstract":
                ga = b["payload"]
                lines += [
                    r"\begin{figure}[!htb]",
                    r"\centering",
                    r"\includegraphics[width=\textwidth]{figures/" + ga["filename"] + ".pdf}",
                    r"\caption*{\textbf{Graphical abstract.} " + convert_manuscript_inline(ga["caption"], ctx, "tex") + "}",
                    r"\end{figure}",
                    "",
                ]
            elif k == "abstract":
                lines += [r"\begin{abstract}", convert_manuscript_inline(b["payload"], ctx, "tex"), r"\end{abstract}", ""]
            elif k == "keywords":
                lines += [r"\begin{keyword}", " \\sep ".join(b["payload"]), r"\end{keyword}", ""]
            elif k == "titlepage":
                continue  # frontmatter already emitted
            elif k == "nomenclature":
                lines.append(r"\section*{Nomenclature}")
                lines.append(r"\begin{table}[!htb]\centering\small\begin{tabular}{ll}\toprule Symbol & Meaning \\\bottomrule")
                for sym, desc in b["payload"]:
                    lines.append(f"{convert_manuscript_inline(sym, ctx, 'tex')} & {convert_manuscript_inline_or_math_tex(desc)} \\\\")
                lines += [r"\bottomrule\end{tabular}\end{table}", ""]
        elif t == "h":
            cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[b["level"]]
            star = "*" if b.get("unnumbered") else ""
            lbl = f"\\label{{{b['label']}}}" if b.get("label") else ""
            lines.append(f"\\{cmd}{star}{{{convert_manuscript_inline(b['text'], ctx, 'tex')}}}{lbl}\n")
        elif t == "p":
            lines.append(convert_manuscript_inline(b["text"], ctx, "tex") + "\n")
        elif t == "items":
            lines.append(r"\begin{itemize}")
            for it in b["items"]:
                lines.append(r"\item " + convert_manuscript_inline(it, ctx, "tex"))
            lines.append(r"\end{itemize}" + "\n")
        elif t == "eq":
            lbl = f"\\label{{eq:{b['label']}}}" if b.get("label") else ""
            lines += [r"\begin{equation}", b["tex"] + lbl, r"\end{equation}", ""]
        elif t == "fig":
            w = b.get("width", 1.0)
            lines += [
                r"\begin{figure}[!htb]",
                r"\centering",
                f"\\includegraphics[width={w:.2f}\\textwidth]{{figures/{b['filename']}.pdf}}",
                f"\\caption{{{convert_manuscript_inline(b['caption'], ctx, 'tex')}}}",
                f"\\label{{fig:{b['key']}}}",
                r"\end{figure}",
                "",
            ]
        elif t == "tab":
            headers = b["headers"]
            n = len(headers)
            align = b.get("align") or ("l" + "c" * (n - 1))
            sz = r"\small" if n <= 6 else r"\footnotesize"
            lines += [
                r"\begin{table}[!htb]",
                r"\centering",
                f"\\caption{{{convert_manuscript_inline(b['caption'], ctx, 'tex')}}}",
                f"\\label{{tab:{b['key']}}}",
                sz,
            ]
            if n >= 8:
                lines.append(r"\resizebox{\textwidth}{!}{%")
            lines += [
                r"\setlength{\tabcolsep}{4.2pt}" if n <= 7 else r"\setlength{\tabcolsep}{3.4pt}",
                r"\renewcommand{\arraystretch}{1.12}",
                f"\\begin{{tabular}}{{{align}}}",
                r"\toprule",
                " & ".join(convert_manuscript_inline(str(h), ctx, "tex") for h in headers) + r" \\",
                r"\midrule",
            ]
            for row in b["rows"]:
                lines.append(" & ".join(convert_manuscript_inline(str(c), ctx, "tex") for c in row) + r" \\")
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}")
            if n >= 8:
                lines.append("}%")
            if b.get("note"):
                lines.append(r"\par\vspace{3pt}\raggedright\footnotesize " + convert_manuscript_inline(b["note"], ctx, "tex") + r"\par")
            lines.append(r"\end{table}" + "\n")

    # Declarations
    lines += [
        r"\section*{CRediT authorship contribution statement}",
        r"Author contributions will be declared with the CRediT taxonomy in the final version (Conceptualization, Methodology, Software, Investigation, Validation, Formal analysis, Writing -- original draft, Writing -- review \& editing, Supervision, Funding acquisition).",
        r"\section*{Declaration of competing interest}",
        r"The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.",
        r"\section*{Data and code availability}",
        r"All simulation scripts, the SHA-256-locked frozen parameter configuration, the per-study simulation logs, numerical result files, statistical analyses and figure-generation scripts are organised in the project repository. These materials will be deposited in a public repository with an archival DOI upon acceptance, and the frozen configuration and analysis scripts are available to reviewers on request. The analysis workflow reproduces every reported number deterministically from the frozen configuration and the recorded random seeds.",
        r"\section*{Declaration of generative AI and AI-assisted technologies in the writing process}",
        r"During the preparation of this work the authors used AI-assisted software development and language tools to assist with code drafting, data processing scripts and language editing. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.",
        r"\section*{Acknowledgements and funding}",
        r"Funding sources and grant numbers will be listed in the final version of the manuscript.",
        r"\bibliographystyle{elsarticle-num}",
        r"\bibliography{refs}",
        r"\end{document}",
    ]
    return "\n".join(lines)


def _tex_escape_text_only(s: str) -> str:
    # Escape LaTeX specials in plain text outside $...$ segments.
    out = []
    for i, part in enumerate(re.split(r"(\$[^$]+\$)", s)):
        if i % 2 == 1:
            out.append(part)
        else:
            out.append("".join(TEX_ESC.get(c, c) for c in part))
    return "".join(out)


def convert_manuscript_inline(text: str, ctx: dict, mode: str) -> str:
    # 1. Replace cross-ref and citation tokens with placeholders before escaping.
    store = []

    def keep(s):
        store.append(s)
        return f"\x00{len(store) - 1}\x00"

    def cite_repl(m):
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        for k in keys:
            if k not in ctx["cite_num"]:
                ctx["cite_num"][k] = len(ctx["cite_order"]) + 1
                ctx["cite_order"].append(k)
        if mode == "tex":
            return keep(r"\cite{" + ",".join(k for k in keys if k in BIB or True) + "}")
        nums = [ctx["cite_num"][k] for k in keys]
        nums.sort()
        return keep("[" + ",".join(str(n) for n in nums) + "]")

    text = normalize_tokens(text)
    text = re.sub(r"\{\{cite:([^}]+)\}\}", cite_repl, text)
    text = re.sub(r"\{\{fig:([^}]+)\}\}", lambda m: keep(r"Fig.~\ref{fig:" + m.group(1).strip() + "}" if mode == "tex" else f"Fig. {ctx['fig_num'].get(m.group(1).strip(), '?')}"), text)
    text = re.sub(r"\{\{tab:([^}]+)\}\}", lambda m: keep(r"Table~\ref{tab:" + m.group(1).strip() + "}" if mode == "tex" else f"Table {ctx['tab_num'].get(m.group(1).strip(), '?')}"), text)
    text = re.sub(r"\{\{eqnum:([^}]+)\}\}", lambda m: keep(r"\ref{eq:" + m.group(1).strip() + "}" if mode == "tex" else str(ctx["eq_num"].get(m.group(1).strip(), "?"))), text)
    text = re.sub(r"\{\{eq:([^}]+)\}\}", lambda m: keep(r"Eq.~\ref{eq:" + m.group(1).strip() + "}" if mode == "tex" else f"Eq. ({ctx['eq_num'].get(m.group(1).strip(), '?')})"), text)
    text = re.sub(r"\$([^$]+)\$", lambda m: keep("$" + (_tex_math_ascii(m.group(1)) if mode == "tex" else m.group(1)) + "$"), text)
    text = re.sub(r"`([^`]+)`", lambda m: keep((r"\texttt{" + _tex_escape_code(m.group(1)) + "}") if mode == "tex" else "`" + m.group(1) + "`"), text)

    # 2. Escape/format remaining text.
    parts = re.split(r"(\x00\d+\x00)", text)
    for i, p in enumerate(parts):
        if p.startswith("\x00") and p.endswith("\x00"):
            continue
        p = _tex_escape_plain(p) if mode == "tex" else p
        p = re.sub(r"\*\*(.+?)\*\*", (r"\\textbf{\1}" if mode == "tex" else r"**\1**"), p)
        if mode == "tex":
            p = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\\emph{\1}", p)
        parts[i] = p
    res = "".join(parts)
    return re.sub(r"\x00(\d+)\x00", lambda m: store[int(m.group(1))], res)


def convert_manuscript_inline_or_math_tex(desc: str) -> str:
    return "".join(f"${_tex_math_ascii(part[1:-1])}$" if i % 2 == 1 else _tex_escape_plain(part) for i, part in enumerate(re.split(r"(\$[^$]+\$)", desc)))


# ---------------------------------------------------------------------------
# Markdown renderer (Pandoc source for DOCX -> PDF via Word COM)
# ---------------------------------------------------------------------------

def render_markdown(blocks: list[dict], meta: dict, title_override: str = "") -> str:
    blocks = [dict(b) for b in blocks]
    ctx = prepare_ctx(blocks, meta.get("abstract", ""))
    # Pre-register citations in reading order so figure/table numbers are fixed.
    # (prepare_ctx scans all blocks in document order already.)

    md: list[str] = []
    if not meta.get("skip_front"):
        md.append(f"# {meta['title']}\n")
        md.append("**Authors:** " + meta.get("authors_plain", "[Author 1], [Author 2] (to be completed)") + "  \n")
        md.append("**Affiliation:** " + meta.get("aff_plain", "[Institution / Department, City, Country — to be completed]") + "  \n")
        md.append("**Corresponding author:** " + meta.get("corr_plain", "[Corresponding author email — to be completed]") + "\n")
        md.append("**Abstract.** " + convert_manuscript_inline(meta["abstract"], ctx, "md") + "\n")
        md.append("**Keywords:** " + "; ".join(meta["keywords"]) + "\n")
    elif title_override:
        md.append(f"# {title_override}\n")

    sec1 = sec2 = sec3 = 0
    for b in blocks:
        t = b["type"]
        if t == "meta":
            k = b["kind"]
            if k == "titlepage":
                tp = b["payload"]
                if mode_abstract_front(md, tp):
                    pass
                md.append(f"# {tp['title']}" if tp.get("as_h1") else "")
            elif k == "abstract":
                md.append("**Abstract.** " + convert_manuscript_inline(b["payload"], ctx, "md") + "\n")
            elif k == "keywords":
                md.append("**Keywords:** " + "; ".join(b["payload"]) + "\n")
            elif k == "highlights":
                md.append("# Highlights\n")
                for h in b["payload"]:
                    md.append(f"- {h}")
                md.append("")
            elif k == "graphical_abstract":
                ga = b["payload"]
                md.append("![**Graphical abstract.** " + convert_manuscript_inline(ga.get("caption", ""), ctx, "md") + f"]({ga['md_path']}){{ width=100% }}\n")
            elif k == "nomenclature":
                md.append("## Nomenclature\n")
                md.append("| Symbol | Meaning |")
                md.append("|:---|:---|")
                for sym, desc in b["payload"]:
                    s_md = convert_manuscript_inline(str(sym), ctx, "md").replace("|", "\\|")
                    d_md = convert_manuscript_inline(str(desc), ctx, "md").replace("|", "\\|")
                    md.append(f"| {s_md} | {d_md} |")
                md.append("")
        elif t == "h":
            lv = b["level"]
            if lv == 1:
                sec1 += 1
                sec2 = sec3 = 0
                num_s = f"{sec1}. "
            elif lv == 2:
                sec2 += 1
                sec3 = 0
                num_s = f"{sec1}.{sec2} "
            else:
                sec3 += 1
                num_s = f"{sec1}.{sec2}.{sec3} "
            prefix = "#" * min(lv + 1, 4)
            md.append(f"{prefix} {num_s}{convert_manuscript_inline(b['text'], ctx, 'md')}\n")
        elif t == "p":
            md.append(convert_manuscript_inline(b["text"], ctx, "md") + "\n")
        elif t == "items":
            for it in b["items"]:
                md.append(f"- {convert_manuscript_inline(it, ctx, 'md')}")
            md.append("")
        elif t == "eq":
            n = ctx["eq_num"][b["label"]] if b.get("label") in ctx["eq_num"] else None
            tag = f" \\qquad ({n})" if n is not None else ""
            md.append(f"$$\n{b['tex']}{tag}\n$$\n")
        elif t == "fig":
            n = ctx["fig_num"][b["key"]]
            img = b.get("md_path") or ("figures/" + b["filename"] + ".png")
            md.append(f"![**Figure {n}.** {convert_manuscript_inline(b['caption'], ctx, 'md')}]({img}){{ width={int(b.get('width', 1.0)*100)}% }}\n")
        elif t == "tab":
            n = ctx["tab_num"][b["key"]]
            md.append(f"**Table {n}.** {convert_manuscript_inline(b['caption'], ctx, 'md')}\n")
            heads = [convert_manuscript_inline(str(h).replace("|", "/"), ctx, "md") for h in b["headers"]]
            md.append("| " + " | ".join(heads) + " |")
            align = b.get("align") or ("l" + "c" * (len(heads) - 1))
            md.append("|" + "|".join(":---" if c == "l" else ":---:" if c == "c" else "---:" for c in align[:len(heads)]) + "|")
            for row in b["rows"]:
                cells = [convert_manuscript_inline(str(c).replace("|", "/"), ctx, "md") for c in row]
                md.append("| " + " | ".join(cells) + " |")
            md.append("")
            if b.get("note"):
                md.append("*Note.* " + convert_manuscript_inline(b["note"], ctx, "md") + "\n")

    # Declarations (mirroring LaTeX backmatter)
    md.append("## CRediT authorship contribution statement\n")
    md.append("Author contributions will be declared with the CRediT taxonomy in the final version (Conceptualization, Methodology, Software, Investigation, Validation, Formal analysis, Writing – original draft, Writing – review & editing, Supervision, Funding acquisition).\n")
    md.append("## Declaration of competing interest\n")
    md.append("The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.\n")
    md.append("## Data and code availability\n")
    md.append("All simulation scripts, the SHA-256-locked frozen parameter configuration, the per-study simulation logs, numerical result files, statistical analyses and figure-generation scripts are organised in the project repository. These materials will be deposited in a public repository with an archival DOI upon acceptance, and the frozen configuration and analysis scripts are available to reviewers on request. The analysis workflow reproduces every reported number deterministically from the frozen configuration and the recorded random seeds.\n")
    md.append("## Declaration of generative AI and AI-assisted technologies in the writing process\n")
    md.append("During the preparation of this work the authors used AI-assisted software development and language tools to assist with code drafting, data processing scripts and language editing. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.\n")
    md.append("## Acknowledgements and funding\n")
    md.append("Funding sources and grant numbers will be listed in the final version of the manuscript.\n")

    # References (numbered by first appearance)
    if ctx["cite_order"]:
        md.append("\n# References\n")
        for i, k in enumerate(ctx["cite_order"], start=1):
            ref_md = BIB[k]["md"]
            ref_md = re.sub(r"\*([^*]+)\*", r"*\1*", ref_md)
            md.append(f"**[{i}]** {ref_md}\n")

    return "\n".join(md)


def mode_abstract_front(md, tp):
    md.append(f"**Title:** {tp['title']}\n")
    md.append(f"**Authors:** {tp['authors']}\n")
    md.append(f"**Affiliations:** {tp['affiliations']}\n")
    md.append(f"**Corresponding author:** {tp['corresponding']}\n")
    return True


def polish_docx(docx_path: Path, body_half_pt: int = 22, line_spacing_twips: int = 300, margin_lr_twips: int = 900, margin_tb_twips: int = 1134) -> None:
    """Patch a Pandoc-generated DOCX zip for clean A4 preprint typography.

    Sets Times New Roman fonts, body size, line spacing, A4 margins and adds a
    centred page-number footer.  Pure zip + XML edit (no python-docx needed).
    """
    import xml.etree.ElementTree as ET

    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
    CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("w", W)
    ET.register_namespace("r", R)

    with zipfile.ZipFile(docx_path, "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}

    # 1. styles.xml: fonts, sizes, spacing.
    styles_root = ET.fromstring(files["word/styles.xml"])
    rpr_default = styles_root.find(f"{{{W}}}docDefaults/{{{W}}}rPrDefault/{{{W}}}rPr")
    if rpr_default is not None:
        rfonts = rpr_default.find(f"{{{W}}}rFonts")
        if rfonts is None:
            rfonts = ET.SubElement(rpr_default, f"{{{W}}}rFonts")
        for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
            rfonts.set(f"{{{W}}}{attr}", "Times New Roman")
    for st in styles_root.findall(f"{{{W}}}style"):
        sid = st.get(f"{{{W}}}styleId", "")
        stype = st.get(f"{{{W}}}type", "")
        rpr = st.find(f"{{{W}}}rPr")
        ppr = st.find(f"{{{W}}}pPr")
        if stype == "paragraph" and sid in ("Normal", "BodyText", "FirstParagraph"):
            if rpr is None:
                rpr = ET.SubElement(st, f"{{{W}}}rPr")
            rf = rpr.find(f"{{{W}}}rFonts")
            if rf is None:
                rf = ET.SubElement(rpr, f"{{{W}}}rFonts")
            for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                rf.set(f"{{{W}}}{attr}", "Times New Roman")
            for tag in ("sz", "szCs"):
                el = rpr.find(f"{{{W}}}{tag}")
                if el is None:
                    el = ET.SubElement(rpr, f"{{{W}}}{tag}")
                el.set(f"{{{W}}}val", str(body_half_pt))
            if ppr is None:
                ppr = ET.SubElement(st, f"{{{W}}}pPr")
            sp = ppr.find(f"{{{W}}}spacing")
            if sp is None:
                sp = ET.SubElement(ppr, f"{{{W}}}spacing")
            sp.set(f"{{{W}}}line", str(line_spacing_twips))
            sp.set(f"{{{W}}}lineRule", "auto")
        if sid.startswith("Heading") and rpr is not None:
            col = rpr.find(f"{{{W}}}color")
            if col is not None:
                col.set(f"{{{W}}}val", "1F2A36")
    files["word/styles.xml"] = ET.tostring(styles_root, encoding="utf-8", xml_declaration=True)

    # 2. document.xml: sectPr margins, A4 size, footer reference; table cell font size.
    doc_root = ET.fromstring(files["word/document.xml"])
    body = doc_root.find(f"{{{W}}}body")
    sect = body.find(f"{{{W}}}sectPr") if body is not None else None
    if sect is None:
        sect = ET.SubElement(body, f"{{{W}}}sectPr")
    pgsz = sect.find(f"{{{W}}}pgSz")
    if pgsz is None:
        pgsz = ET.SubElement(sect, f"{{{W}}}pgSz")
    pgsz.set(f"{{{W}}}w", "11906")
    pgsz.set(f"{{{W}}}h", "16838")
    pgmar = sect.find(f"{{{W}}}pgMar")
    if pgmar is None:
        pgmar = ET.SubElement(sect, f"{{{W}}}pgMar")
    pgmar.set(f"{{{W}}}left", str(margin_lr_twips))
    pgmar.set(f"{{{W}}}right", str(margin_lr_twips))
    pgmar.set(f"{{{W}}}top", str(margin_tb_twips))
    pgmar.set(f"{{{W}}}bottom", str(margin_tb_twips))
    pgmar.set(f"{{{W}}}header", "567")
    pgmar.set(f"{{{W}}}footer", "567")

    fref = ET.Element(f"{{{W}}}footerReference", {f"{{{W}}}type": "default", f"{{{R}}}id": "rIdFooter1"})
    sect.insert(0, fref)

        # Make tables fit 100% page width with deterministic fixed column widths,
    # inline (non-display) math in cells, 8.5pt table text/math, repeating headers.
    M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    ET.register_namespace("m", M)

    def _tag(ns, name):
        return f"{{{ns}}}{name}"

    def _txt_len_units(s):
        w = 0.0
        for ch in s:
            if ch in "il.,:;|'!()[] ":
                w += 48.0
            elif ch.isupper() or ch.isdigit():
                w += 102.0
            elif ch in "mw@+-=*/":
                w += 115.0
            else:
                w += 88.0
        return w

    def _cell_min_width(tc):
        # Estimate required width (twips) so numeric/math segments do not wrap.
        best = 0.0
        for p_el in tc.findall(f"{{{W}}}p"):
            cur_plain = 0.0
            max_math = 0.0
            for child in list(p_el):
                if child.tag == _tag(M, "oMath"):
                    mtext = "".join(t.text or "" for t in child.iter(_tag(M, "t")))
                    mw = _txt_len_units(mtext) + 160.0
                    max_math = max(max_math, mw)
                else:
                    for r in child.findall(f".//{{{W}}}t"):
                        pass
                    t = "".join(t.text or "" for t in child.iter(_tag(W, "t")))
                    cur_plain = max(cur_plain, _txt_len_units(t))
            # longest word of plain text + widest math segment
            all_plain = " ".join(t.text or "" for t in p_el.iter(_tag(W, "t")))
            longest_word = max((_txt_len_units(w) for w in all_plain.split()), default=0.0)
            best = max(best, max(cur_plain, longest_word, max_math) + 150.0)
        return best

    for tbl in doc_root.iter(_tag(W, "tbl")):
        # Unwrap display-math containers (oMathPara) inside cells into inline oMath.
        for p_el in tbl.iter(_tag(W, "p")):
            kids = list(p_el)
            for idx, ch in enumerate(kids):
                if ch.tag == _tag(M, "oMathPara"):
                    p_el.remove(ch)
                    offset = 0
                    for om in list(ch):
                        if om.tag == _tag(M, "oMath"):
                            p_el.insert(idx + offset, om)
                            offset += 1
        # Remove oMathParaPr centre justification side effects on paragraphs: left-align table cells.
        for p_el in tbl.iter(_tag(W, "p")):
            ppr = p_el.find(f"{{{W}}}pPr")
            if ppr is not None:
                jc = ppr.find(f"{{{W}}}jc")
                if jc is not None:
                    jc.set(f"{{{W}}}val", "left")
            else:
                ppr = ET.Element(f"{{{W}}}pPr")
                p_el.insert(0, ppr)
                jc = ET.SubElement(ppr, f"{{{W}}}jc")
                jc.set(f"{{{W}}}val", "left")
        # Font size 8.5pt for both text runs and math runs inside cells.
        for p_el in tbl.iter(_tag(W, "p")):
            ppr = p_el.find(f"{{{W}}}pPr")
            mrpr = ppr.find(f"{{{W}}}rPr") if ppr is not None else None
            if mrpr is None and ppr is not None:
                mrpr = ET.SubElement(ppr, f"{{{W}}}rPr")
            if mrpr is not None:
                for tag in ("sz", "szCs"):
                    el = mrpr.find(f"{{{W}}}{tag}")
                    if el is None:
                        el = ET.SubElement(mrpr, f"{{{W}}}{tag}")
                    el.set(f"{{{W}}}val", "17")
        for r in list(tbl.iter(f"{{{W}}}r")) + list(tbl.iter(_tag(M, "r"))):
            rpr = r.find(f"{{{W}}}rPr")
            if rpr is None:
                rpr = ET.Element(f"{{{W}}}rPr")
                mrpr_tag = r.find(f"{{{M}}}rPr")
                if mrpr_tag is not None:
                    r.insert(list(r).index(mrpr_tag) + 1, rpr)
                else:
                    r.insert(0, rpr)
            for tag in ("sz", "szCs"):
                el = rpr.find(f"{{{W}}}{tag}")
                if el is None:
                    el = ET.SubElement(rpr, f"{{{W}}}{tag}")
                el.set(f"{{{W}}}val", "17")

        trs = tbl.findall(f"{{{W}}}tr")
        ncols = max(len(tr.findall(f"{{{W}}}tc")) for tr in trs)
        raw_req = [620.0] * ncols
        max_full = [0.0] * ncols
        for tr in trs:
            tcs = tr.findall(f"{{{W}}}tc")
            for j in range(min(ncols, len(tcs))):
                mw = _cell_min_width(tcs[j])
                raw_req[j] = max(raw_req[j], min(mw, 3600.0))
                max_full[j] = max(max_full[j], mw)
        # For numeric columns (narrow content) allow full width; for wide prose columns cap their share.
        req = [min(max(raw_req[j], min(max_full[j], 2600.0)), 3600.0) for j in range(ncols)]
        total_w = 11906 - 2 * margin_lr_twips
        floor = 640.0
        # Water-filling proportional allocation with minimum floor.
        fixed = [False] * ncols
        alloc = [0.0] * ncols
        rem_w = float(total_w)
        for _ in range(ncols + 2):
            unfixed = [j for j in range(ncols) if not fixed[j]]
            if not unfixed:
                break
            s = sum(req[j] for j in unfixed) or 1.0
            hit = False
            for j in unfixed:
                a = rem_w * req[j] / s
                if a < floor:
                    alloc[j] = floor
                    fixed[j] = True
                    rem_w -= floor
                    hit = True
            if not hit:
                for j in unfixed:
                    alloc[j] = rem_w * req[j] / s
                break
        widths = [int(round(a)) for a in alloc]
        diff = total_w - sum(widths)
        widths[ncols - 1] += diff

        tblPr = tbl.find(f"{{{W}}}tblPr")
        if tblPr is None:
            tblPr = ET.Element(f"{{{W}}}tblPr")
            tbl.insert(0, tblPr)
        tblW = tblPr.find(f"{{{W}}}tblW")
        if tblW is None:
            tblW = ET.SubElement(tblPr, f"{{{W}}}tblW")
        tblW.set(f"{{{W}}}w", str(total_w))
        tblW.set(f"{{{W}}}type", "dxa")
        tblLayout = tblPr.find(f"{{{W}}}tblLayout")
        if tblLayout is None:
            tblLayout = ET.SubElement(tblPr, f"{{{W}}}tblLayout")
        tblLayout.set(f"{{{W}}}type", "fixed")
        # Tighter cell left/right margins (72 twips = 3.6 pt).
        old_mar = tblPr.find(f"{{{W}}}tblCellMar")
        if old_mar is not None:
            tblPr.remove(old_mar)
        cm = ET.SubElement(tblPr, f"{{{W}}}tblCellMar")
        for side in ("left", "right"):
            m_el = ET.SubElement(cm, f"{{{W}}}{side}")
            m_el.set(f"{{{W}}}w", "72")
            m_el.set(f"{{{W}}}type", "dxa")

        grid = tbl.find(f"{{{W}}}tblGrid")
        if grid is not None:
            tbl.remove(grid)
        grid = ET.Element(f"{{{W}}}tblGrid")
        # insert after tblPr
        pr_idx = list(tbl).index(tblPr)
        tbl.insert(pr_idx + 1, grid)
        for wv in widths:
            gc = ET.SubElement(grid, f"{{{W}}}gridCol")
            gc.set(f"{{{W}}}w", str(wv))

        for r_i, tr in enumerate(trs):
            trPr = tr.find(f"{{{W}}}trPr")
            if trPr is None:
                trPr = ET.Element(f"{{{W}}}trPr")
                tr.insert(0, trPr)
            if trPr.find(f"{{{W}}}cantSplit") is None:
                ET.SubElement(trPr, f"{{{W}}}cantSplit")
            if r_i == 0 and trPr.find(f"{{{W}}}tblHeader") is None:
                ET.SubElement(trPr, f"{{{W}}}tblHeader")
            for j, tc in enumerate(tr.findall(f"{{{W}}}tc")):
                if j >= len(widths):
                    continue
                tcPr = tc.find(f"{{{W}}}tcPr")
                if tcPr is None:
                    tcPr = ET.Element(f"{{{W}}}tcPr")
                    tc.insert(0, tcPr)
                tcW = tcPr.find(f"{{{W}}}tcW")
                if tcW is None:
                    tcW = ET.SubElement(tcPr, f"{{{W}}}tcW")
                tcW.set(f"{{{W}}}w", str(widths[j]))
                tcW.set(f"{{{W}}}type", "dxa")

    # Enforce ECMA-376 child element order inside property containers so Word
    # opens the document cleanly without a repair prompt.
    orders = {
        _tag(W, "pPr"): [
            "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl",
            "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
            "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
            "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
            "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment",
            "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange",
        ],
        _tag(W, "tblPr"): [
            "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
            "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
            "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription",
        ],
        _tag(W, "trPr"): [
            "cnfStyle", "divId", "gridBefore", "gridAfter", "wBefore", "wAfter", "cantSplit",
            "trHeight", "tblHeader", "tblCellSpacing", "jc", "hidden",
        ],
        _tag(W, "tcPr"): [
            "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap",
            "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark",
        ],
    }
    for tag_name, order_list in orders.items():
        rank = {f"{{{W}}}{name}": i for i, name in enumerate(order_list)}
        for el in list(doc_root.iter(tag_name)):
            kids = list(el)
            kids.sort(key=lambda ch: rank.get(ch.tag, 999))
            for ch in kids:
                el.remove(ch)
            for ch in kids:
                el.append(ch)

    files["word/document.xml"] = ET.tostring(doc_root, encoding="utf-8", xml_declaration=True)

    # 3. Relationships + content types + footer part.
    rels_root = ET.fromstring(files["word/_rels/document.xml.rels"])
    rel = ET.SubElement(rels_root, f"{{{REL_NS}}}Relationship")
    rel.set("Id", "rIdFooter1")
    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer")
    rel.set("Target", "footer1.xml")
    files["word/_rels/document.xml.rels"] = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)

    ct_root = ET.fromstring(files["[Content_Types].xml"])
    ov = ET.SubElement(ct_root, f"{{{CT_NS}}}Override")
    ov.set("PartName", "/word/footer1.xml")
    ov.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml")
    files["[Content_Types].xml"] = ET.tostring(ct_root, encoding="utf-8", xml_declaration=True)

    # Write a clean PAGE field footer XML.
    files["word/footer1.xml"] = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{W}">'
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
        '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r>'
        '<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
        '</w:p></w:ftr>'
    ).encode("utf-8")

    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)


