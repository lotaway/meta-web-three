import part01 from './zh-CN/part-01'
import part02 from './zh-CN/part-02'
import part03 from './zh-CN/part-03'
import part04 from './zh-CN/part-04'
import part05 from './zh-CN/part-05'
import part06 from './zh-CN/part-06'
import part07 from './zh-CN/part-07'
import mes01 from './zh-CN/mes-01'
import mes02 from './zh-CN/mes-02'
import mes03 from './zh-CN/mes-03'

export default {
  ...part01,
  ...part02,
  ...part03,
  ...part04,
  ...part05,
  ...part06,
  ...part07,
  mes: {
    ...mes01.mes,
    ...mes02.mes,
    ...mes03.mes,
  }
}
