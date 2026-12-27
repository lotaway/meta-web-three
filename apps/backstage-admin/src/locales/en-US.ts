import part01 from './en-US/part-01'
import part02 from './en-US/part-02'
import part03 from './en-US/part-03'
import part04 from './en-US/part-04'
import part05 from './en-US/part-05'
import part06 from './en-US/part-06'
import part07 from './en-US/part-07'
import mes01 from './en-US/mes-01'
import mes02 from './en-US/mes-02'
import mes03 from './en-US/mes-03'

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
