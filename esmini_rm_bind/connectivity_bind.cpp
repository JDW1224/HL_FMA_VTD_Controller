// Minimal pybind11 wrapper around esmini's real RoadManager (the same C++
// library drawtonomy compiles to WASM) -- exposes ONLY road/junction
// connectivity (predecessor/successor links + junction connections/laneLinks),
// nothing about geometry or lane widths. odr_map.py's own code still does
// geometry sampling, lane width, and the lane-level Dijkstra routing; this
// just replaces where the raw <link>/<junction> data comes from, so junction
// connectivity is resolved identically to the reference viewer instead of by
// our own from-scratch XML reading.
#include <cstdio>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "RoadManager.hpp"

namespace py = pybind11;
using namespace roadmanager;

static std::string contact_point_str(ContactPointType cp)
{
    return cp == ContactPointType::CONTACT_POINT_END ? "end" : "start";
}

static py::object element_ref(const OpenDrive &od, const RoadLink *link)
{
    if (link == nullptr)
    {
        return py::none();
    }
    py::dict d;
    if (link->GetElementType() == RoadLink::ELEMENT_TYPE_ROAD)
    {
        Road *r = od.GetRoadById(link->GetElementId());
        d["elementType"] = std::string("road");
        d["elementId"]   = r != nullptr ? r->GetIdStr() : std::to_string(link->GetElementId());
    }
    else if (link->GetElementType() == RoadLink::ELEMENT_TYPE_JUNCTION)
    {
        Junction *j = od.GetJunctionById(link->GetElementId());
        d["elementType"] = std::string("junction");
        d["elementId"]   = j != nullptr ? j->GetIdStr() : std::to_string(link->GetElementId());
    }
    else
    {
        return py::none();
    }
    d["contactPoint"] = contact_point_str(link->GetContactPointType());
    return d;
}

static py::dict load_connectivity(const std::string &xodr_path)
{
    // Road/Junction cross-referencing inside RoadManager.cpp (e.g. resolving a
    // <predecessor elementType="junction"> string id to a real Junction*) goes
    // through the process-wide singleton Position::GetOpenDrive(), NOT
    // whichever OpenDrive instance happens to be around -- constructing a
    // local `OpenDrive od(path)` leaves that singleton empty and silently
    // breaks nearly every link resolution (verified: 1268/1302 came back
    // ID_UNDEFINED that way). Must load through the singleton itself, exactly
    // like esminiRMLib's RM_Init does.
    OpenDrive &od = *Position::GetOpenDrive();
    if (!od.LoadOpenDriveFile(xodr_path.c_str(), true))
    {
        throw std::runtime_error("esmini RoadManager: failed to load " + xodr_path);
    }
    if (od.GetNumOfRoads() == 0)
    {
        throw std::runtime_error("esmini RoadManager: loaded but found 0 roads in " + xodr_path);
    }

    py::dict roads;
    for (unsigned int i = 0; i < od.GetNumOfRoads(); i++)
    {
        Road *r = od.GetRoadByIdx(i);
        if (r == nullptr)
        {
            continue;
        }
        py::dict entry;
        id_t jid = r->GetJunction();
        if (jid == ID_UNDEFINED)
        {
            entry["junction"] = std::string("-1");
        }
        else
        {
            Junction *j        = od.GetJunctionById(jid);
            entry["junction"]  = j != nullptr ? j->GetIdStr() : std::to_string(jid);
        }
        entry["predecessor"] = element_ref(od, r->GetLink(LinkType::PREDECESSOR));
        entry["successor"]   = element_ref(od, r->GetLink(LinkType::SUCCESSOR));
        roads[py::str(r->GetIdStr())] = entry;
    }

    py::dict junctions;
    for (unsigned int i = 0; i < od.GetNumOfJunctions(); i++)
    {
        Junction *j = od.GetJunctionByIdx(i);
        if (j == nullptr)
        {
            continue;
        }
        py::list conns;
        for (const auto &c : j->GetConnections())
        {
            Road *in  = c->GetIncomingRoad();
            Road *out = c->GetConnectingRoad();
            if (in == nullptr || out == nullptr)
            {
                continue;
            }
            py::dict cd;
            cd["incomingRoad"]   = in->GetIdStr();
            cd["connectingRoad"] = out->GetIdStr();
            cd["contactPoint"]   = contact_point_str(c->GetContactPoint());
            py::list links;
            for (unsigned int k = 0; k < c->GetNumberOfLaneLinks(); k++)
            {
                JunctionLaneLink *ll = c->GetLaneLink(k);
                links.append(py::make_tuple(ll->from_, ll->to_));
            }
            cd["laneLinks"] = links;
            conns.append(cd);
        }
        junctions[py::str(j->GetIdStr())] = conns;
    }

    py::dict out;
    out["roads"]     = roads;
    out["junctions"] = junctions;
    // esmini's logger writes straight to the process's stdio buffers, which
    // (block-buffered once fd 1/2 aren't a tty) can otherwise sit unflushed
    // until well after a caller has restored its own fd redirection.
    fflush(nullptr);
    return out;
}

PYBIND11_MODULE(esmini_rm, m)
{
    m.doc() = "Road/junction connectivity from esmini's real RoadManager (identical to drawtonomy's engine)";
    m.def("load_connectivity",
          &load_connectivity,
          py::arg("xodr_path"),
          "Load an OpenDRIVE file with esmini's RoadManager and return "
          "{'roads': {id: {junction, predecessor, successor}}, "
          "'junctions': {id: [{incomingRoad, connectingRoad, contactPoint, laneLinks}]}}");
}
