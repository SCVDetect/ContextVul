
import io.shiftleft.semanticcpg.language._
import io.shiftleft.codepropertygraph.generated.nodes.{CfgNode,Call,Return}
@main def exec(src: String, dest: String) = {
  importCode.c(src)
  run.ossdataflow
  val out = new java.io.PrintWriter(dest)
  try {
    cpg.method.filterNot(_.isExternal).l.foreach { m =>
      val file = new java.io.File(m.filename).getName
      out.println(s"M\t$file\t${m.id}\t${m.name}")
      m.ast.l.foreach {
        case n: CfgNode if n.lineNumber.isDefined && !Set("METHOD","METHOD_RETURN","BLOCK","METHOD_PARAMETER_OUT").contains(n.label) =>
          val kind = n match {
            case c: Call if !c.name.startsWith("<operator>") => "call"
            case _: Return => "return"
            case _ => "other"
          }
          out.println(s"N\t$file\t${m.id}\t${n.id}\t${n.lineNumber.get}\t$kind")
          n._reachingDefOut.foreach { dst =>
            out.println(s"E\t$file\t${m.id}\t${n.id}\t${dst.id}\tREACHING_DEF")
          }
          n._cdgOut.foreach { dst =>
            out.println(s"E\t$file\t${m.id}\t${n.id}\t${dst.id}\tCDG")
          }
        case _ => ()
      }
    }
    out.println("DONE")
  } finally out.close()
}
